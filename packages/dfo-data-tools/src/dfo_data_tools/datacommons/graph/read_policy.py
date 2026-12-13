"""Optional whole-read deadline and one duplicate at the measured endpoint p90."""

from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextvars import ContextVar, copy_context
from threading import Event
from time import monotonic

from pydantic import Field, PositiveFloat
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, ReadErrorFactory
from dfo_data_tools.platform.telemetry.request_metrics import current_metrics

_POOL = ThreadPoolExecutor(max_workers=64, thread_name_prefix="graph-budget")
_DUPLICATES = ThreadPoolExecutor(max_workers=8, thread_name_prefix="graph-hedge")


_finished: ContextVar[Event | None] = ContextVar("graph_read_finished", default=None)


def read_finished() -> bool:
    """Stop the losing attempt before any retry. An in-flight HTTP call can still finish."""
    event = _finished.get()
    return event is not None and event.is_set()


class ReadPolicy(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DFO_GRAPH_")
    bound_reads: bool = False
    hedge_p90_ms: dict[str, PositiveFloat] = Field(default_factory=dict)

    def run[T](
        self,
        path: str,
        deadline: float | None,
        read: Callable[[float | None], T],
        error: ReadErrorFactory,
    ) -> T:
        metrics = current_metrics.get()
        if not self.bound_reads and metrics is None:
            return read(deadline)
        start = monotonic()
        hedged = cut = False
        endpoint = (
            path
            if path.removeprefix("un") in {"/v2/node", "/v2/observation", "/v2/resolve"}
            else "other"
        )
        cap = start + 2.5
        end = cap if deadline is None else min(deadline, cap)
        pending: set[Future[T]] = set()
        try:
            if not self.bound_reads:
                return read(deadline)
            if start >= end:
                raise error("graph caller deadline expired")
            finished = Event()

            def attempt(duplicate: bool) -> T:
                nonlocal hedged
                if finished.is_set() or monotonic() >= end:
                    raise error("graph read no longer needed")
                if duplicate:
                    hedged = True
                _finished.set(finished)
                return read(end)

            primary = _POOL.submit(copy_context().run, attempt, False)
            pending.add(primary)
            delay = self.hedge_p90_ms.get(endpoint)
            if delay is not None and start + delay / 1000 < end:
                ready, _ = wait(pending, timeout=max(0, start + delay / 1000 - monotonic()))
                if not ready and not primary.done() and monotonic() < end:
                    pending.add(_DUPLICATES.submit(copy_context().run, attempt, True))
            while pending and monotonic() < end:
                ready, _ = wait(
                    pending, timeout=max(0, end - monotonic()), return_when=FIRST_COMPLETED
                )
                for result in ready:
                    pending.remove(result)
                    if result.exception() is None:
                        return result.result()
                if not pending:
                    return primary.result()
            raise error("graph read exceeded its absolute deadline")
        except GraphDeadlineExceededError as exc:
            cut = True
            if self.bound_reads and end == cap:
                exc.read_budget_exhausted = True
            raise
        finally:
            if pending:
                finished.set()
            for future in pending:
                future.cancel()
            if metrics is not None:
                metrics.read(endpoint, (monotonic() - start) * 1000, hedged=hedged, cut=cut)
