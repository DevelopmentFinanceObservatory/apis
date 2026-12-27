"""The offline native Search route and per-case stores used by answer replays."""

from __future__ import annotations

import json
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any

from search.eval.v2_requests import unchanged_base

_PRINCIPAL_HEADER = "x-dfo-principal"
_PRINCIPAL = "replay-first-party"
HEADERS = {"accept": "application/json", _PRINCIPAL_HEADER: _PRINCIPAL}


@dataclass(slots=True)
class _V2Case:
    """The doubles route 4 writes to and reads from for one case: the definition rows, the
    spend ledger, and the dataset store a `base` body's definition is read from, and the
    re-asks of the case's ambiguous names with v1's answer to each."""

    definitions: Any
    ledger: Any
    stored: Any
    reasks: list[dict[str, Any]] = field(default_factory=list)
    node_types: dict[str, Sequence[str] | None] = field(default_factory=dict)


_CASE: ContextVar[_V2Case | None] = ContextVar("v2_case", default=None)


def native_app(cell: Any, *, actual_store: Any | None = None) -> Any:
    """The `/v2` app with the search group over `cell`, its definition rows, ledger and
    dataset store the current case's doubles (`_CASE`), and its edit checks over the bound
    code index and the graph `cell` holds. Every caller's minute bucket is
    full on each request, since the replay posts faster than any limit."""
    import itertools

    from dfo_apis.datasets.admission.principals import Grant, Principals
    from dfo_apis.v2.answer.route import AnswerCallers, AnswerServices
    from dfo_apis.v2.edit_checks import edit_checks
    from dfo_apis.v2.limits.minute import MinuteBuckets
    from dfo_apis.v2.mount import RouteGroup, build_v2_app
    from dfo_data_tools.indexes.code_index.model.shared import get_index
    from dfo_data_tools.platform.runtime.config import CallerSettings

    def case() -> _V2Case:
        current = _CASE.get()
        if current is None:
            raise RuntimeError("a v2 request outside a replayed case")
        return current

    def recording_checks():
        checks = edit_checks(code_index=get_index(), graph=cell.get().graph)
        observed = case().node_types

        def types(dcids: list[str]) -> Mapping[str, Sequence[str] | None]:
            values = checks.types(dcids)
            observed.update(values)
            return values

        return replace(checks, types=types)

    minutes = itertools.count(step=60 * 10**9)
    from dfo_apis.v2.limits.spend import live_ledger

    services = AnswerServices(
        callers=AnswerCallers(
            principals=Principals(header=_PRINCIPAL_HEADER, secrets=((_PRINCIPAL, Grant.publish),)),
            caller=CallerSettings(),
        ),
        ledger=live_ledger if actual_store is not None else lambda: case().ledger,
        definitions=(lambda: actual_store)
        if actual_store is not None
        else lambda: case().definitions,
        buckets=MinuteBuckets(clock=lambda: next(minutes)),
    )
    # The search group reads only the runtime's store.
    stores: Any = SimpleNamespace(
        store=actual_store if actual_store is not None else _CaseStore(case)
    )
    return build_v2_app(
        [RouteGroup.SEARCH],
        search_deps=cell,
        search_answers=services,
        datasets=stores,
        # Routes 4 and 7 check each edit they offer against the graph the replay pins, the
        # bank's reader in the cell, so the checks' `typeOf` reads replay from the bank.
        edit_checks=recording_checks,
    )


class _CaseStore:
    """The dataset store of the current case (`_CASE`)."""

    def __init__(self, case: Callable[[], _V2Case]) -> None:
        self._case = case

    def transaction(self, *, deadline: float | None = None) -> Any:
        return self._case().stored.transaction(deadline=deadline)


def _stored(request: Mapping[str, Any]) -> dict[str, Any]:
    """The stored definition of the dataset a resubmit posts back unchanged, by id: the
    definition its `base` body names, the identity the resubmit posts."""
    from dfo_apis.search.models.request import ResubmitIdentityEntry
    from dfo_apis.stores.specs.reader import StoredDefinition

    base = unchanged_base(request)
    if base is None:
        return {}
    entry = ResubmitIdentityEntry.model_validate(request["input"]["entries"][0])
    document = entry.identity.model_dump(exclude_none=True)
    return {
        base: StoredDefinition(
            spec_id=base,
            schema_version=1,
            identity=document,
            identity_bytes=json.dumps(document, sort_keys=True).encode(),
            identity_digest="sha256:replay",
            identity_version=str(document["identity_version"]),
        )
    }


@contextmanager
def replay_case(request: Mapping[str, Any]) -> Generator[_V2Case]:
    """Bind fresh per-case stores for a native answer and its subsequent reads."""
    from tests.apis.v2.answer.doubles import Definitions, Ledger
    from tests.apis.v2.options_support import StoredDatasets

    case = _V2Case(
        definitions=Definitions(), ledger=Ledger(), stored=StoredDatasets(_stored(request))
    )
    token = _CASE.set(case)
    try:
        yield case
    finally:
        _CASE.reset(token)
