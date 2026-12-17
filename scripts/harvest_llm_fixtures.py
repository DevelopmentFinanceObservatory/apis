"""Harvest missing LLM fixtures into `tests/fixtures/llm_responses.json`.

The script replays the engine against frozen graph fixtures and calls the live LLM for missing
prompts. Live recording hashes prompts built from live menus. Offline replay uses frozen menus,
so the fixture keys differ.

Two collectors find keys: the offline pytest suite and extraction over the 35 distinct
role-direction queries. The suite runs every corpus case through
`tests/eval/test_corpus_offline.py`, so its run reaches the corpus keys too. It runs in a
subprocess because pytest blocks outbound HTTP. The extraction pass uses FakeLLM and runs
in-process.

Collection repeats to a fixed point because answering an Extraction prompt can change the next
Bind prompt. Each new key gets one live call. A pass merges after every call succeeds. Call,
parse, schema, or `--max-passes` failures leave that pass unwritten.

Pytest passes only on exit 0, or exit 1 when every failure is a `MissingFixtureError` for a key
in the harvest file or followed a miss logged during that test (an app test turns a miss into a
500). Any other failure stops collection before any live LLM call, and the error lists every
such test. A module that fails to import counts as such a failure, serially and under xdist. A
run that reports fewer tests than it collected also stops collection, because the tests that
never ran requested no keys. `--pytest-args "--deselect <id>"` steps past an unrelated broken
test.

The pytest collector runs offline under the suite's own configuration: `_collector_env` removes
credentials and `LANGFUSE_*` variables, and `tests/conftest.py` supplies the offline graph base,
coverage index and catalogue. Pytest imports the `-p` outcome plugin before that conftest, so
`tests/_harvest_outcome_plugin.py` imports no engine code. Only the harvest process needs
`GEMINI_API_KEY`. The harvest process sets the same placeholder graph base for its own
engine imports when none is set.

The pytest collector runs under pytest-xdist with `--workers` processes (default `auto`). Each
worker classifies its own failures and logs FakeLLM calls to its own harvest file; the pass merges
those files before reading them. Set `SEARCH_RECORD_REQUESTS`, `SEARCH_RECORD_SCENARIOS` or
`SEARCH_RECORD_BASELINE_DEPTH` to 1 and the collector runs serially, because those recording
modes fail under xdist.

Before collection, a key whose schema fingerprint (the part before the colon) belongs to none of
the recorded schemas is dropped, because no prompt can request it again and the key-shape test in
`tests/fixtures/test_keys.py` fails on it. The step backs up the bank, prints the count dropped per
stale fingerprint, and writes the bank only when something was dropped.

After convergence, pruning keeps every key requested on the final pass, hit or miss. `FakeLLM`
records both outcomes. A miss-only set is empty at convergence. A narrowed `--pytest-args` run
skips pruning because its key set is incomplete. The prune backs up the bank,
prints proposed drops, and refuses an empty reached set against a non-empty bank, a drop of a key
resolved during this run, or a drop over 90%. The bound always applies. Measured valid drops were
54.6%, 65.4%, and about 66%.

Usage:
    uv run python scripts/harvest_llm_fixtures.py
    uv run python scripts/harvest_llm_fixtures.py --max-passes 5
    uv run python scripts/harvest_llm_fixtures.py --workers 4
    uv run python scripts/harvest_llm_fixtures.py --pytest-args "-k engine"
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import yaml
from pydantic import BaseModel

_ENGINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ENGINE_ROOT / "src"))
sys.path.insert(0, str(_ENGINE_ROOT))
if __name__ == "__main__":
    # `tests.fixtures` loads `dfo_apis.search.runtime.config`, which requires SEARCH_GRAPH_BASE at import. The
    # harvest reads no live graph, so an unroutable placeholder keeps a bare environment importable.
    # Only the CLI sets it: a pytest process importing this module would otherwise leave it set and
    # enable the live tests that gate on SEARCH_GRAPH_BASE at their own import.
    os.environ.setdefault("SEARCH_GRAPH_BASE", "https://graph.offline.invalid")

from tests._harvest_outcome_plugin import (  # noqa: E402
    OUTCOME_PATH_ENV,
    worker_harvest_paths,
)
from tests._harvest_outcome_plugin import (  # noqa: E402
    SCHEMA_VERSION as OUTCOME_SCHEMA_VERSION,
)
from tests.fixtures import HARVEST_MISS_PATH_ENV, MissingFixtureError  # noqa: E402
from tests.fixtures.keys import schema_fingerprint  # noqa: E402

if TYPE_CHECKING:
    from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM

_FIXTURES_DIR = _ENGINE_ROOT / "tests" / "fixtures"
_BANK_PATH = _FIXTURES_DIR / "llm_responses.json"
_DIRECTION_CASES_YAML = _ENGINE_ROOT / "corpus" / "direction" / "role_direction_cases.yaml"


class HarvestError(RuntimeError):
    """The harvest failed after zero or more committed passes.

    The failing pass leaves the bank and fixture file unchanged.
    """


@dataclass(frozen=True)
class Miss:
    """One FakeLLM miss, as captured by tests.fixtures._append_harvest_line."""

    key: str
    schema_name: str
    system: str
    prompt: str


@dataclass(frozen=True)
class PassObservations:
    """Everything one collection pass learned, parsed from its harvest file.

    `misses` (only "miss"-outcome lines) is what the resolve loop consumes.
    `requested` (every line, hit or miss) is what the prune step consumes --
    see harvest()'s own `final_pass_keys` and the module docstring's account
    of why a miss-only set is the wrong "reachable" definition."""

    misses: dict[str, Miss]
    requested: frozenset[str]


def _harvest_line(path: Path, line_no: int, line: str) -> dict:
    """Parse a harvest line as an object, raising `HarvestError` with its file and line if invalid.

    FakeLLM writes each JSON record in one call, so malformed data makes the pass outcome unknown.
    """
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as exc:
        raise HarvestError(
            f"{path} line {line_no} is not valid JSON ({exc.msg}); the harvest file's "
            "own record of this pass is unreadable, so the pass is not read as converged"
        ) from exc
    if not isinstance(obj, dict):
        raise HarvestError(
            f"{path} line {line_no} is a {type(obj).__name__}, not a JSON object; the "
            "harvest file's own record of this pass is unreadable, so the pass is not "
            "read as converged"
        )
    return obj


def _read_harvest_lines(harvest_file: Path) -> list[str]:
    """Read the harvest file or raise `HarvestError` if it is inaccessible."""
    try:
        return harvest_file.read_text().splitlines()
    except OSError as exc:
        raise HarvestError(
            f"harvest file {harvest_file} is unreadable ({exc}); the pass's own record "
            "of what it collected cannot be read, so the pass is not read as converged"
        ) from exc


def _parse_miss_lines(harvest_file: Path, lines: Iterable[str]) -> dict[str, Miss]:
    """Return misses deduplicated by fixture key. Hit lines carry no prompt.

    Skip blank lines. `_harvest_line` names malformed input in errors.
    """
    misses: dict[str, Miss] = {}
    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        obj = _harvest_line(harvest_file, line_no, line)
        if obj.get("outcome") != "miss":
            continue
        misses[obj["key"]] = Miss(
            key=obj["key"],
            schema_name=obj["schema_name"],
            system=obj["system"],
            prompt=obj["prompt"],
        )
    return misses


def _parse_requested_keys(harvest_file: Path, lines: Iterable[str]) -> frozenset[str]:
    """Return every requested key, including hits.

    Missing keys raise `HarvestError`.
    """
    keys: set[str] = set()
    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            keys.add(_harvest_line(harvest_file, line_no, line)["key"])
        except KeyError as exc:
            raise HarvestError(
                f"{harvest_file} line {line_no} carries no {exc.args[0]!r} field; the "
                "harvest file's own record of this pass is unreadable, so the pass is "
                "not read as converged"
            ) from exc
    return frozenset(keys)


_RECORDED_SCHEMA_NAMES = (
    "Extraction",
    "Target",
    "_UniversalBindOutput",
    "QuantityOutput",
    "StatedWordsOutput",
    "ExclusionRead",
)


type Stage = Literal["extract", "bind", "quantity", "stated_words", "exclusion_read", "fallback"]


def _schema_and_stage(schema_name: str) -> tuple[type[BaseModel], Stage]:
    """Map `Extraction`, `Target`, `_UniversalBindOutput`, `QuantityOutput`,
    `StatedWordsOutput` and `ExclusionRead` to a schema and stage.

    `Target` is the parser contract's reading, which the raw_text door asks the Gemini
    fallback for (`parser_fallback.read_with_gemini`) when no parser service answers.

    Unknown names raise `HarvestError`.
    """
    if schema_name == "Target":
        from dfo_apis.search.runtime.clients.parser_contract import Target

        return Target, "fallback"
    if schema_name == "Extraction":
        from dfo_apis.search.reading.model_reads.extract import Extraction

        return Extraction, "extract"
    if schema_name == "_UniversalBindOutput":
        from dfo_apis.search.binding.bind import _UniversalBindOutput

        return _UniversalBindOutput, "bind"
    if schema_name == "QuantityOutput":
        from dfo_apis.search.reading.matches.quantity import QuantityOutput

        return QuantityOutput, "quantity"
    if schema_name == "StatedWordsOutput":
        from dfo_apis.search.binding.stated_words_read import StatedWordsOutput

        return StatedWordsOutput, "stated_words"
    if schema_name == "ExclusionRead":
        from dfo_apis.search.reading.matches.exclusion_admission import ExclusionRead

        return ExclusionRead, "exclusion_read"
    raise HarvestError(
        f"no schema registered for schema_name={schema_name!r}; add it to "
        f"_schema_and_stage in {Path(__file__).name} before harvesting"
    )


@dataclass
class Budget:
    """The live calls a harvest may make: at most `max_calls`, and at most `max_cost` US
    dollars at `price_in` and `price_out` per million input and output tokens (thinking
    tokens bill as output). `calls`, `input_tokens` and `output_tokens` count what the run
    has spent so far."""

    max_calls: int | None = None
    max_cost: float | None = None
    price_in: float = 0.0
    price_out: float = 0.0
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def cost(self) -> float:
        return (self.input_tokens * self.price_in + self.output_tokens * self.price_out) / 1e6

    def spent(self) -> bool:
        """Whether the next call would start past either cap."""
        return (self.max_calls is not None and self.calls >= self.max_calls) or (
            self.max_cost is not None and self.cost >= self.max_cost
        )

    def charge(self, usage: Mapping[str, int] | None) -> None:
        self.calls += 1
        if usage:
            self.input_tokens += usage.get("input_tokens", 0)
            self.output_tokens += usage.get("output_tokens", 0) + usage.get("thought_tokens", 0)

    def charge_failed(self, miss: Miss) -> None:
        """Count a call whose answer the schema refused. It reports no usage, so its input
        is estimated at four characters a token and its output at none."""
        self.calls += 1
        self.input_tokens += (len(miss.system) + len(miss.prompt)) // 4

    def line(self) -> str:
        return (
            f"{self.calls} call(s), {self.input_tokens} input and {self.output_tokens} output "
            f"token(s), ${self.cost:.2f}"
        )


def _stage_llm(llm: SupportsLLM, stage: Stage) -> SupportsLLM:
    """`llm` as `stage` calls it: the fallback's model (`Settings.parser_fallback_model`)
    for a `Target`, which sets no thinking level, as `read_with_gemini` calls it; every other
    stage on its own thinking level (`for_stage`)."""
    from dfo_apis.search.runtime.clients.llm import for_stage, with_model
    from dfo_apis.search.runtime.config import settings

    if stage == "fallback":
        return with_model(llm, settings().parser_fallback_model)
    return for_stage(llm, stage)


@dataclass(frozen=True)
class HarvestResult:
    bank: dict
    added_per_pass: list[int]
    passes_run: int
    final_pass_keys: frozenset[str]
    """Every key `collect_pass()` observed REQUESTED (hit or miss) on the
    convergent final pass -- see harvest()'s own return and
    PassObservations.requested. This is the "still live" set _prune_bank
    uses to drop keys nothing reaches anymore; it is deliberately not the
    final pass's miss set, which is empty by definition on convergence."""
    unanswerable: Mapping[str, str] = field(default_factory=dict)
    """Each key whose every attempt the schema refused, with the last refusal's reason. No
    fixture records it, so the tests that request it still miss."""
    newly_recorded: frozenset[str] = frozenset()
    """Every key THIS run resolved via a live call, across every pass --
    not `bank`'s full contents, which also holds keys `existing` already
    had. `_prune_with_safeguards` refuses if the drop set ever intersects
    this: a key just paid for must have been requested on the pass that
    resolved it, so dropping one means the reachable-set accounting is
    broken, not that the key is dead."""

    @property
    def total_added(self) -> int:
        return sum(self.added_per_pass)


async def harvest(
    *,
    existing: Mapping[str, object],
    llm: SupportsLLM,
    collect_pass: Callable[[], PassObservations],
    write_bank: Callable[[dict], None],
    max_passes: int = 10,
    budget: Budget | None = None,
    concurrency: int = 1,
    attempts: int = 1,
) -> HarvestResult:
    """Collect and resolve misses until a pass finds no key absent from `bank`.

    `collect_pass` returns deduplicated misses and every requested key. The final requested set
    supports pruning. Convergence succeeds even when this run adds no keys.

    Resolve each new key once with its stage's thinking-level pin, at most `concurrency` calls
    at a time. Merge and write only after all calls succeed, leaving the prior bank intact on
    failure. New keys on `max_passes` raise `HarvestError` before those keys are sent to the
    LLM. A spent `budget` starts no further call: the answers already paid for are written,
    and `HarvestError` reports the spend. An answer the schema refuses (`LLMInfraError`) is
    asked again under the next seed, up to `attempts` calls in all; a key refused every time
    is set aside as unanswerable and not asked again. The bank is also written after every
    hundred answers, so a failure later in a pass keeps what was paid for.
    """
    from dfo_apis.search.runtime.clients.llm import reseeded
    from dfo_apis.search.runtime.errors import LLMInfraError

    budget = budget or Budget()
    gate = asyncio.Semaphore(concurrency)
    bank = dict(existing)
    added_per_pass: list[int] = []
    newly_recorded: set[str] = set()
    unanswerable: dict[str, str] = {}
    for pass_num in range(1, max_passes + 1):
        # The direction collector calls `asyncio.run`, which needs a thread with no running loop.
        obs = await asyncio.to_thread(collect_pass)
        misses = obs.misses
        new = {
            key: miss for key, miss in misses.items() if key not in bank and key not in unanswerable
        }
        if not new:
            added_per_pass.append(0)
            return HarvestResult(
                bank=bank,
                added_per_pass=added_per_pass,
                passes_run=pass_num,
                final_pass_keys=obs.requested,
                unanswerable=unanswerable,
                newly_recorded=frozenset(newly_recorded),
            )
        if pass_num == max_passes:
            raise HarvestError(
                f"still finding new keys ({len(new)}) on pass {max_passes}, the "
                "configured --max-passes bound; not calling the LLM for them. The bank "
                "is left at its last fully-resolved state. Re-run with a higher "
                "--max-passes if the corpus genuinely needs more passes, or investigate "
                "why collection keeps finding new keys (e.g. a non-deterministic prompt)."
            )
        resolved: dict[str, object] = {}

        async def resolve(key: str, miss: Miss, resolved: dict[str, object]) -> None:
            async with gate:
                schema, stage = _schema_and_stage(miss.schema_name)
                caller = _stage_llm(llm, stage)
                for _ in range(attempts):
                    if budget.spent():
                        return
                    try:
                        parsed, usage = await caller.generate_structured(
                            prompt=miss.prompt, system=miss.system, schema=schema
                        )
                    except LLMInfraError as exc:
                        budget.charge_failed(miss)
                        unanswerable[key] = f"{exc}: {exc.__cause__}"
                        caller = reseeded(caller)
                        continue
                    budget.charge(usage)
                    unanswerable.pop(key, None)
                    resolved[key] = parsed.model_dump(mode="json")
                    if len(resolved) % 100 == 0:
                        write_bank({**bank, **resolved})
                        print(f"{len(resolved)} answer(s) this pass; {budget.line()}", flush=True)
                    return

        try:
            async with asyncio.TaskGroup() as group:
                for key, miss in new.items():
                    group.create_task(resolve(key, miss, resolved))
        except ExceptionGroup as failed:
            # The first failure stands for the pass, as it did when calls ran one at a time.
            raise failed.exceptions[0] from None
        bank.update(resolved)
        newly_recorded.update(resolved)
        write_bank(bank)
        added_per_pass.append(len(resolved))
        print(
            f"pass {pass_num}: resolved {len(resolved)}/{len(new)} new key(s), "
            f"{len(unanswerable)} unanswerable so far; {budget.line()}"
        )
        if len(resolved) + sum(key in unanswerable for key in new) < len(new):
            raise HarvestError(
                f"budget spent on pass {pass_num} ({budget.line()}); {len(new) - len(resolved)} "
                "key(s) left unresolved. The answers paid for are written to the bank."
            )
    # Unreachable: the pass_num == max_passes branch above always returns or
    # raises before the loop would otherwise exhaust.
    raise AssertionError("unreachable")


def _run_pass_subprocess(
    *, cmd: Sequence[str], env: Mapping[str, str], ok_returncodes: Sequence[int]
) -> subprocess.CompletedProcess:
    result = subprocess.run(cmd, cwd=_ENGINE_ROOT, env=dict(env))
    if result.returncode not in ok_returncodes:
        raise HarvestError(
            f"`{' '.join(cmd)}` exited {result.returncode} (expected one of "
            f"{list(ok_returncodes)}); aborting harvest without writing anything"
        )
    return result


def _direction_corpus_queries() -> list[str]:
    """Return unique query strings in case-file order."""
    cases = yaml.safe_load(_DIRECTION_CASES_YAML.read_text())
    seen: dict[str, None] = {}
    for case in cases:
        seen.setdefault(case["query"], None)
    return list(seen)


def _direction_corpus_collect(*, harvest_path: Path) -> None:
    """Run extraction over direction queries and append every requested key to the shared file.

    Extraction reads no live graph, so this collector runs in-process, under the release the
    suite serves (`tests.data_tools.release.support.build_session_release`), published to a
    temporary directory and bound as a request binds its own. A fresh `FakeLLM` per query
    reloads fixtures written earlier in the same pass. The key hashes the query and the
    system prompt template, with its year left as `[[YEAR]]`, so the collector needs no
    pinned date.
    """
    from dfo_apis.search.reading.model_reads.extract import extract as _extract
    from dfo_data_tools.indexes.binding.release import bound_served_release
    from dfo_data_tools.release.serving.service import ReleaseService
    from tests.data_tools.release.support import build_session_release
    from tests.fixtures import FakeLLM

    old_env = os.environ.get(HARVEST_MISS_PATH_ENV)
    os.environ[HARVEST_MISS_PATH_ENV] = str(harvest_path)
    try:
        with tempfile.TemporaryDirectory(prefix="harvest-release-") as root_dir:
            root = Path(root_dir)
            (root / "releases").mkdir()
            uri = (root / "releases").as_uri()
            build_session_release(uri)
            local_dir = root / "local"
            local_dir.mkdir()
            service = ReleaseService(uri=uri, local_dir=local_dir)
            try:
                with bound_served_release(service):
                    for query in _direction_corpus_queries():
                        # FakeLLM logs the miss before raising.
                        with contextlib.suppress(MissingFixtureError):
                            asyncio.run(_extract(query, llm=FakeLLM()))
            finally:
                service.close()
    finally:
        if old_env is None:
            os.environ.pop(HARVEST_MISS_PATH_ENV, None)
        else:
            os.environ[HARVEST_MISS_PATH_ENV] = old_env


def _read_outcome_summary(outcome_path: Path) -> dict:
    """Read the pytest outcome summary or raise `HarvestError` if it is unknown or invalid."""
    try:
        summary = json.loads(outcome_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise HarvestError(
            f"pytest outcome summary at {outcome_path} is missing or unreadable ({exc}); the "
            "pass's outcome cannot be established, so it is not read as converged"
        ) from exc
    if not isinstance(summary, dict):
        raise HarvestError(
            f"pytest outcome summary at {outcome_path} is a {type(summary).__name__}, not a "
            "JSON object; refusing to read a summary this code cannot interpret"
        )
    if summary.get("schema_version") != OUTCOME_SCHEMA_VERSION:
        raise HarvestError(
            f"pytest outcome summary at {outcome_path} does not carry "
            f"schema_version {OUTCOME_SCHEMA_VERSION} (got {summary.get('schema_version')!r}); "
            "refusing to read a summary this code cannot interpret"
        )
    return summary


def _check_pytest_outcome(
    *,
    returncode: int,
    outcome_path: Path,
    harvest_file: Path,
    where: str,
    accept_failures: bool = False,
) -> None:
    """Accept exit 0 with no failures, or exit 1 when every failure traces to a collected miss.

    A failure traces to a miss when it is a `MissingFixtureError` whose key appears in
    `harvest_file`, or when the plugin saw a miss logged while that test ran
    (`misses_during`). Other exits, malformed summaries, unrelated failures (a module that failed
    to collect among them), missing keys, and a run that reported fewer tests than it collected
    raise `HarvestError` before any LLM call. One error lists every unrelated failure.
    Under `accept_failures` the unrelated failures are listed and the pass goes on: a run
    that changes what a model reads lets tests fail on their assertions once the reading is
    recorded, and the misses the rest of the suite logs still need answers.
    """
    # Validate the summary for both accepted exit codes.
    summary = _read_outcome_summary(outcome_path)
    if returncode not in (0, 1):
        raise HarvestError(
            f"{where}: pytest exited {returncode}, which is neither 0 (all passed) nor 1 "
            "(test failures); the pass did not run to a completed suite, so it is not read "
            "as converged"
        )
    failures = summary.get("failures")
    if not isinstance(failures, list):
        raise HarvestError(
            f"{where}: pytest outcome summary at {outcome_path} carries no `failures` list; "
            "the pass's outcome cannot be established"
        )
    collected = summary.get("collected")
    reported = summary.get("reported")
    if not isinstance(collected, int) or not isinstance(reported, int):
        raise HarvestError(
            f"{where}: pytest outcome summary at {outcome_path} carries no integer `collected` "
            "and `reported` counts; whether every collected test ran cannot be established"
        )
    if reported < collected:
        raise HarvestError(
            f"{where}: pytest collected {collected} test(s) but only {reported} reported an "
            "outcome; the run stopped before the rest ran (xdist shuts down after "
            "--max-worker-restart worker crashes), so their fixture keys were never requested "
            "and the pass is not read as converged"
        )
    if returncode == 0:
        if failures:
            raise HarvestError(
                f"{where}: pytest exited 0 but its outcome summary records "
                f"{len(failures)} failing test(s); the two disagree, so the pass is not read "
                "as converged"
            )
        return
    if not failures:
        raise HarvestError(
            f"{where}: pytest exited 1 but its outcome summary records no failing test; the "
            "outcome cannot be established, so the pass is not read as converged"
        )
    # A collateral failure followed a missing fixture that the code under test turned into
    # another error (an app test sees a 500). The miss is in the harvest file.
    unexplained = [
        failure
        for failure in failures
        if failure.get("exception_type") != MissingFixtureError.__name__
        and failure.get("misses_during", 0) == 0
    ]
    if unexplained:
        listed = "\n".join(
            f"  {failure.get('nodeid')!r}: {failure.get('exception_type')!r}"
            for failure in unexplained
        )
        if accept_failures:
            print(f"{where}: {len(unexplained)} test(s) failed without a miss:\n{listed}")
            unexplained = []
    if unexplained:
        raise HarvestError(
            f"{where}: {len(unexplained)} test(s) failed with neither a missing FakeLLM fixture "
            f"nor a failure that followed one:\n{listed}\nThe suite is broken for a reason this "
            "pass cannot collect as a miss, so the pass is not read as converged and no fixture "
            'is written. Fix the test, or pass `--pytest-args "--deselect <id>"` to step past '
            "an unrelated one (a narrowed run skips the prune)."
        )
    collected_keys = _parse_requested_keys(harvest_file, _read_harvest_lines(harvest_file))
    missing_keys = [
        failure.get("fixture_key")
        for failure in failures
        if failure.get("exception_type") == MissingFixtureError.__name__
        and (not failure.get("fixture_key") or failure["fixture_key"] not in collected_keys)
    ]
    if missing_keys:
        raise HarvestError(
            f"{where}: pytest failed on missing fixture(s) {missing_keys!r} that the harvest "
            f"file {harvest_file} does not carry; the pass did not capture those misses, so it "
            "is not read as converged"
        )


_SERIAL_RECORDING_ENV_VARS = (
    "SEARCH_RECORD_REQUESTS",
    "SEARCH_RECORD_SCENARIOS",
    "SEARCH_RECORD_BASELINE_DEPTH",
)
"""Recording modes in `tests/apis/search` that fail a test run under xdist; set to 1, the collector
runs serially."""


def _parallel_args(env: Mapping[str, str], *, workers: str) -> list[str]:
    """Return the pytest arguments that run the collector under xdist, or serially when recording."""
    if any(env.get(var) == "1" for var in _SERIAL_RECORDING_ENV_VARS):
        return ["-p", "no:xdist"]
    return ["-n", workers]


_PYTEST_COLLECTION_ENV_VARS = ("PYTEST_ADDOPTS", "PYTEST_PLUGINS")
"""Environment variables pytest reads on every invocation, independent of
any CLI argument, that can narrow or otherwise change which tests are
collected. `main()`'s decision to skip pruning trusts `--pytest-args` alone
to know whether a run was narrowed (see the prune gate at the bottom of
`main()`), so an inherited value for any of these would let a run look
unfiltered while the collector actually ran a subset. Stripped from the
collector subprocess's environment in `_live_collect_pass`, not from this
process's own `os.environ`, so the harvest keeps behaving the same
regardless of what the invoking shell set.
"""


def _strip_pytest_collection_env(env: dict[str, str]) -> None:
    """Remove pytest collection overrides from `env` and report each removed value."""
    for var in _PYTEST_COLLECTION_ENV_VARS:
        value = env.pop(var, None)
        if value is not None:
            print(
                f"Ignoring inherited {var}={value!r}: the harvest's pytest collector "
                "excludes it from the child environment, since --pytest-args is the "
                "only narrowing the prune gate checks for."
            )


_CHILD_CREDENTIAL_VARS = ("GEMINI_API_KEY", "SEARCH_GRAPH_TOKEN", "SEARCH_GRAPH_BASE")
"""Credentials the harvest process needs for live LLM calls and the pytest collector must not see.
A credential in the collector's environment un-skips live tests, which can hang or reach the
network. Without `SEARCH_GRAPH_BASE`, `tests/conftest.py` sets its offline placeholder for the
engine imports it makes. The outcome plugin loads before that conftest and reads no settings."""


def _collector_env(*, harvest_path: Path) -> dict[str, str]:
    """Build the environment the pytest collector runs under.

    Credentials and `LANGFUSE_*` variables are removed, and the harvest file path is set.
    `tests/conftest.py` supplies everything else the offline suite needs.
    """
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in _CHILD_CREDENTIAL_VARS and not k.startswith("LANGFUSE_")
    }
    env[HARVEST_MISS_PATH_ENV] = str(harvest_path)
    return env


def _merge_worker_harvest_files(harvest_path: Path) -> None:
    """Append every xdist worker's harvest file to `harvest_path` and delete it."""
    with harvest_path.open("a", encoding="utf-8") as merged:
        for worker_path in worker_harvest_paths(harvest_path):
            merged.write(worker_path.read_text(encoding="utf-8"))
            worker_path.unlink()


def _live_collect_pass(
    *,
    harvest_path: Path,
    pytest_args: Sequence[str],
    workers: str = "auto",
    accept_failures: bool = False,
) -> PassObservations:
    """Run the pytest and direction-query collectors into a fresh harvest file.

    Pytest runs under `_collector_env` with the outcome plugin, on `workers` xdist processes unless
    a recording mode needs a serial run. Inherited collection overrides are stripped. The workers'
    harvest files merge into `harvest_path`, and the summary is validated before the direction
    collector or any LLM call.

    Return deduplicated misses and every requested key from the merged file.
    """
    harvest_path.write_text("")
    for stale in worker_harvest_paths(harvest_path):
        stale.unlink()
    env = _collector_env(harvest_path=harvest_path)
    _strip_pytest_collection_env(env)
    outcome_path = harvest_path.with_name("pytest_outcome.json")
    outcome_path.unlink(missing_ok=True)
    pytest_run = _run_pass_subprocess(
        # `python -m pytest` puts the repo root on `sys.path` before plugin arguments resolve.
        cmd=[
            "uv",
            "run",
            "python",
            "-m",
            "pytest",
            "-q",
            *_parallel_args(env, workers=workers),
            "-p",
            "tests._harvest_outcome_plugin",
            *pytest_args,
        ],
        env={**env, OUTCOME_PATH_ENV: str(outcome_path)},
        ok_returncodes=(0, 1),
    )
    _merge_worker_harvest_files(harvest_path)
    _check_pytest_outcome(
        returncode=pytest_run.returncode,
        outcome_path=outcome_path,
        harvest_file=harvest_path,
        where="pytest collector",
        accept_failures=accept_failures,
    )
    _direction_corpus_collect(harvest_path=harvest_path)
    lines = _read_harvest_lines(harvest_path)
    return PassObservations(
        misses=_parse_miss_lines(harvest_path, lines),
        requested=_parse_requested_keys(harvest_path, lines),
    )


def _write_bank(bank: dict, *, path: Path = _BANK_PATH) -> None:
    from tests.fixtures.record import _write_json

    _write_json(path, bank)


def _current_fingerprints() -> frozenset[str]:
    """The `Name@fingerprint` prefix every recorded schema's keys carry today."""
    schemas = (_schema_and_stage(name)[0] for name in _RECORDED_SCHEMA_NAMES)
    return frozenset(f"{schema.__name__}@{schema_fingerprint(schema)}" for schema in schemas)


def _drop_stale_fingerprints(bank: dict, *, bank_path: Path = _BANK_PATH) -> dict:
    """Drop every key whose fingerprint no recorded schema has, and return the bank.

    A schema change moves its fingerprint, so the keys recorded under the old one can never be
    requested again. The bank is backed up before the drop and is returned as given when nothing
    is stale. Keys without `:` are metadata and pass through unchanged.
    """
    current = _current_fingerprints()
    stale_counts: dict[str, int] = {}
    kept: dict = {}
    for key, value in bank.items():
        fingerprint = key.split(":", 1)[0]
        if ":" not in key or fingerprint in current:
            kept[key] = value
        else:
            stale_counts[fingerprint] = stale_counts.get(fingerprint, 0) + 1
    if not stale_counts:
        return bank

    sidecar = bank_path.with_name(bank_path.name + ".prestale")
    _write_bank(bank, path=sidecar)
    print(f"Pre-drop bank backed up to {sidecar}")
    breakdown = ", ".join(f"{count} {fp}" for fp, count in sorted(stale_counts.items()))
    print(
        f"Stale fingerprints: dropping {sum(stale_counts.values())}/{len(bank)} key(s): {breakdown}"
    )
    _write_bank(kept, path=bank_path)
    return kept


_PRUNE_MAX_DROP_FRACTION = 0.90
"""A high, unconditional backstop -- see the module docstring's safeguard
(5). A narrowed `--pytest-args` run is handled upstream by main() skipping
the prune outright, not by this bound; what this guards is a near-total,
zero-new-call drop on an UNFILTERED run whose `reached` set is wrongly small
for some other reason (a collector silently under-reporting, say), and it
sits above every legitimate drop measured so far. No override flag: a drop
this large is always worth a human look, not a flag to skip past."""


class PruneRefused(RuntimeError):
    """A prune failed a safety check; no pruned bank was written."""


def _sidecar_path(bank_path: Path) -> Path:
    return bank_path.with_name(bank_path.name + ".preprune")


def _prune_bank(bank: dict, *, reached: frozenset[str]) -> tuple[dict, dict[str, int]]:
    """Remove fixtures outside `reached` and return the bank plus counts by schema.

    `reached` includes hit and miss keys from the converged pass. Keys without `:` are metadata
    and pass through unchanged.
    """
    dropped_by_schema: dict[str, int] = {}
    pruned: dict = {}
    for key, value in bank.items():
        if ":" not in key or key in reached:
            pruned[key] = value
            continue
        schema_name = key.split(":", 1)[0].split("@", 1)[0]
        dropped_by_schema[schema_name] = dropped_by_schema.get(schema_name, 0) + 1
    return pruned, dropped_by_schema


def _prune_with_safeguards(
    bank: dict,
    *,
    reached: frozenset[str],
    newly_recorded: frozenset[str] = frozenset(),
    bank_path: Path = _BANK_PATH,
) -> tuple[dict, dict[str, int]]:
    """Back up the bank before checking the reached set.

    Empty reach raises `PruneRefused`. Report proposed drops, then check newly recorded keys and the
    maximum drop fraction.
    """
    sidecar = _sidecar_path(bank_path)
    _write_bank(bank, path=sidecar)
    print(f"Pre-prune bank backed up to {sidecar}")

    if bank and not reached:
        raise PruneRefused(
            f"reachable set is empty against a {len(bank)}-key bank -- this is exactly the "
            "signature of a converged pass reporting no misses, read as reaching nothing "
            "(see the module docstring). Refusing rather than emptying the bank. Pre-prune "
            f"bank is intact at {bank_path} and backed up at {sidecar}."
        )

    pruned, dropped_by_schema = _prune_bank(bank, reached=reached)
    dropped_keys = frozenset(bank) - frozenset(pruned)
    total_dropped = len(dropped_keys)
    if total_dropped:
        breakdown = ", ".join(
            f"{count} {schema}" for schema, count in sorted(dropped_by_schema.items())
        )
        print(f"Prune would drop {total_dropped}/{len(bank)} key(s): {breakdown}")
    else:
        print("Prune would drop 0 key(s).")

    paid_for_and_dropped = dropped_keys & newly_recorded
    if paid_for_and_dropped:
        raise PruneRefused(
            f"prune would drop {len(paid_for_and_dropped)} key(s) this very run just resolved "
            "and paid for -- a logical impossibility if the reachable-set accounting is "
            "correct, since a key just answered must have been requested on the pass that "
            f"resolved it. Refusing. Sample: {sorted(paid_for_and_dropped)[:5]}. Pre-prune "
            f"bank is intact at {bank_path} and backed up at {sidecar}."
        )

    fraction = total_dropped / len(bank) if bank else 0.0
    if fraction > _PRUNE_MAX_DROP_FRACTION:
        raise PruneRefused(
            f"prune would drop {total_dropped}/{len(bank)} key(s) ({fraction:.0%}), over the "
            f"{_PRUNE_MAX_DROP_FRACTION:.0%} sanity bound -- see _PRUNE_MAX_DROP_FRACTION's own "
            f"docstring for the narrow gap this catches. Refusing. Pre-prune bank is intact at "
            f"{bank_path} and backed up at {sidecar}."
        )
    return pruned, dropped_by_schema


def _report(
    result: HarvestResult,
    *,
    existing_count: int,
    dropped_by_schema: Mapping[str, int],
    final_count: int,
) -> None:
    print(f"passes run: {result.passes_run}")
    for i, added in enumerate(result.added_per_pass, start=1):
        print(f"  pass {i}: {added} new key(s)")
    if result.total_added == 0:
        print(f"No new keys found across {result.passes_run} pass(es).")
    else:
        print(f"Added {result.total_added} key(s) across {result.passes_run} pass(es).")
    total_dropped = sum(dropped_by_schema.values())
    if total_dropped == 0:
        print("Prune: 0 orphaned key(s) dropped.")
    else:
        breakdown = ", ".join(
            f"{count} {schema}" for schema, count in sorted(dropped_by_schema.items())
        )
        print(f"Prune: {total_dropped} orphaned key(s) dropped ({breakdown}).")
    print(f"Bank: {existing_count} entries before, {final_count} after.")


def main() -> None:
    import argparse

    from dfo_apis.search.runtime.clients.llm import LLM

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-passes",
        type=int,
        default=10,
        help="Abort (without writing) if the fixed point isn't reached within this many passes.",
    )
    parser.add_argument(
        "--pytest-args",
        default="",
        help=(
            "Extra arguments forwarded to the pytest collector, e.g. '-k engine'. "
            "Any non-empty value narrows collection, so this run still harvests "
            "but skips pruning -- run without --pytest-args to prune."
        ),
    )
    parser.add_argument(
        "--workers",
        default="auto",
        help=(
            "pytest-xdist worker count for the pytest collector (default: auto). The collector "
            "runs serially when SEARCH_RECORD_REQUESTS, SEARCH_RECORD_SCENARIOS or "
            "SEARCH_RECORD_BASELINE_DEPTH is 1."
        ),
    )
    parser.add_argument(
        "--max-calls", type=int, default=None, help="Stop before the live call past this count."
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        help="Stop before a live call once the spend reaches this many US dollars.",
    )
    parser.add_argument(
        "--price-in",
        type=float,
        default=0.0,
        help="US dollars per million input tokens, for --max-cost and the spend report.",
    )
    parser.add_argument(
        "--price-out",
        type=float,
        default=0.0,
        help="US dollars per million output and thinking tokens.",
    )
    parser.add_argument(
        "--concurrency", type=int, default=1, help="Live calls in flight at once (default 1)."
    )
    parser.add_argument(
        "--accept-failures",
        action="store_true",
        help=(
            "List tests that fail without a miss and harvest the rest, for a run that changes "
            "what a model reads. A run under it skips the prune."
        ),
    )
    parser.add_argument(
        "--attempts",
        type=int,
        default=1,
        help="Calls per key before an answer the schema refuses sets the key aside.",
    )
    args = parser.parse_args()
    budget = Budget(
        max_calls=args.max_calls,
        max_cost=args.max_cost,
        price_in=args.price_in,
        price_out=args.price_out,
    )

    recorded = json.loads(_BANK_PATH.read_text())
    existing = _drop_stale_fingerprints(recorded, bank_path=_BANK_PATH)
    live_llm = LLM()
    # Preserve quoted arguments as single argv entries for pytest.
    pytest_args = shlex.split(args.pytest_args) if args.pytest_args else []

    print(
        f"LLM fixture harvest (existing bank: {len(recorded)} entries; "
        f"max_passes={args.max_passes}; requires GEMINI_API_KEY)"
    )

    with tempfile.TemporaryDirectory(prefix="harvest_llm_fixtures_") as tmp_dir:
        harvest_path = Path(tmp_dir) / "misses.jsonl"

        def collect_pass() -> PassObservations:
            return _live_collect_pass(
                harvest_path=harvest_path,
                pytest_args=pytest_args,
                workers=args.workers,
                accept_failures=args.accept_failures,
            )

        try:
            result = asyncio.run(
                harvest(
                    existing=existing,
                    llm=live_llm,
                    collect_pass=collect_pass,
                    write_bank=_write_bank,
                    max_passes=args.max_passes,
                    budget=budget,
                    concurrency=args.concurrency,
                    attempts=args.attempts,
                )
            )
        except HarvestError as exc:
            print(f"HARVEST FAILED: {exc}", file=sys.stderr)
            print(f"Live spend: {budget.line()}", file=sys.stderr)
            sys.exit(1)
    print(f"Live spend: {budget.line()}")
    for key, reason in result.unanswerable.items():
        print(f"Unanswerable: {key}: {reason}")

    if pytest_args or args.accept_failures:
        print(
            "Pruning skipped: --pytest-args narrows the pytest collector, so this "
            "run's reached set is not a full harvest's -- run without --pytest-args "
            "to prune."
        )
        pruned_bank, dropped_by_schema = result.bank, {}
    else:
        try:
            pruned_bank, dropped_by_schema = _prune_with_safeguards(
                result.bank, reached=result.final_pass_keys, newly_recorded=result.newly_recorded
            )
        except PruneRefused as exc:
            print(f"PRUNE REFUSED: {exc}", file=sys.stderr)
            sys.exit(1)
    if pruned_bank != result.bank:
        _write_bank(pruned_bank)
    _report(
        result,
        existing_count=len(recorded),
        dropped_by_schema=dropped_by_schema,
        final_count=len(pruned_bank),
    )


if __name__ == "__main__":
    main()
