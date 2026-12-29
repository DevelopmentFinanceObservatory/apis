"""Optional whole-read deadline and one duplicate at the measured endpoint p90."""

from collections.abc import Callable, Generator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Condition, Event
from time import monotonic

from pydantic import Field, PositiveFloat, PositiveInt, PrivateAttr
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_data_tools.datacommons.graph.errors import (
    GraphDeadlineExceededError,
    GraphReadError,
    ReadErrorFactory,
)
from dfo_data_tools.platform.runtime.executor import submit_with_context
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.telemetry.request_metrics import current_metrics

_DUPLICATES = ThreadPoolExecutor(max_workers=8, thread_name_prefix="graph-hedge")
_interactive = ContextVar("interactive_graph_reads", default=False)
_finished: ContextVar[tuple[Event, float] | None] = ContextVar("graph_read_finished", default=None)


@contextmanager
def interactive_graph_reads() -> Generator[None]:
    """Activate the configured policy only for a request on an opted-in client.

    Search also lends its client to background skills and conversion builds.
    """
    token = _interactive.set(True)
    try:
        yield
    finally:
        _interactive.reset(token)


def read_finished() -> bool:
    """Stop the losing attempt before any retry. An in-flight HTTP call can still finish."""
    state = _finished.get()
    return state is not None and (state[0].is_set() or monotonic() >= state[1])


def watching_read() -> bool:
    """Whether an interactive request may abandon this response body."""
    return _finished.get() is not None


def _definitive(exc: BaseException) -> bool:
    """Only transport and transient HTTP failures can benefit from waiting for a peer."""
    if not isinstance(exc, GraphReadError):
        # Includes a front-door refusal, byte cap or unexpected defect.
        return True
    status = exc.upstream_status
    return status is not None and status < 500 and status not in {408, 429}


class ReadPolicy(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DFO_GRAPH_")
    bound_reads: bool = False
    hedge_p90_ms: dict[str, PositiveFloat] = Field(default_factory=dict)
    slots: PositiveInt = 64
    _pool: ThreadPoolExecutor | None = PrivateAttr(default=None)
    _admission: Condition = PrivateAttr(default_factory=Condition)
    _running: int = PrivateAttr(default=0)
    _closed: bool = PrivateAttr(default=False)

    def model_post_init(self, context: object) -> None:
        if self.bound_reads:
            self._pool = ThreadPoolExecutor(
                max_workers=self.slots, thread_name_prefix="graph-budget"
            )

    def _acquire(self, timeout: float, error: ReadErrorFactory) -> None:
        with self._admission:
            if not self._admission.wait_for(
                lambda: self._closed or self._running < self.slots, timeout
            ):
                raise error("graph deadline expired waiting for admission")
            if self._closed:
                raise RuntimeError("graph client closed")
            self._running += 1

    def _release(self) -> None:
        with self._admission:
            self._running -= 1
            self._admission.notify()

    def close(self) -> None:
        if self._pool is not None:
            with self._admission:
                self._closed = True
                self._admission.notify_all()
            self._pool.shutdown(wait=False, cancel_futures=True)

    def for_request(self) -> "ReadPolicy":
        return self if _interactive.get() else UNBOUNDED

    def run[T](
        self,
        path: str,
        deadline: float | None,
        read: Callable[[float | None], T],
        error: ReadErrorFactory,
        *,
        admission_timeout: float = 30,
    ) -> T:
        # Preserve the distinction before applying the ambient request limit.
        # Large membership and observation reads specify explicit deadlines.
        use_default = deadline is None
        deadline = bounded_deadline(deadline)
        metrics = current_metrics.get()
        if not self.bound_reads and metrics is None:
            return read(deadline)
        received = monotonic()
        hedged = cut = limited = False
        endpoint = (
            path
            if path.removeprefix("un") in {"/v2/node", "/v2/observation", "/v2/resolve"}
            else "other"
        )
        pending: set[Future[T]] = set()
        try:
            if self._pool is None:
                return read(deadline)
            # Queue time consumes only the caller's deadline. Without one,
            # bound admission by the existing transport timeout. A losing
            # primary keeps its slot until its HTTP request finishes.
            timeout = admission_timeout if deadline is None else max(0, deadline - received)
            self._acquire(timeout, error)
            start = monotonic()
            cap = start + 2.5
            limited = use_default and (deadline is None or cap < deadline)
            end = cap if limited or deadline is None else deadline
            finished = Event()

            def attempt(duplicate: bool) -> T:
                nonlocal hedged
                if finished.is_set() or monotonic() >= end:
                    raise error("graph read no longer needed")
                if duplicate:
                    hedged = True
                _finished.set((finished, end))
                return read(end)

            try:
                if start >= end:
                    raise error("graph caller deadline expired")
                primary = submit_with_context(self._pool, attempt, False)
            except BaseException:
                self._release()
                raise
            primary.add_done_callback(lambda _: self._release())
            pending.add(primary)
            delay = self.hedge_p90_ms.get(endpoint)
            if delay is not None and start + delay / 1000 < end:
                ready, _ = wait(pending, timeout=max(0, start + delay / 1000 - monotonic()))
                if not ready and not primary.done() and monotonic() < end:
                    pending.add(submit_with_context(_DUPLICATES, attempt, True))
            while pending:
                ready, _ = wait(
                    pending, timeout=max(0, end - monotonic()), return_when=FIRST_COMPLETED
                )
                if not ready:
                    raise error("graph read exceeded its absolute deadline")
                for result in ready:
                    pending.remove(result)
                    failure = result.exception()
                    if failure is not None and _definitive(failure):
                        return result.result()
                for result in ready:
                    if result.exception() is None:
                        return result.result()
            return primary.result()
        except GraphDeadlineExceededError as exc:
            cut = True
            if limited:
                exc.read_budget_exhausted = True
            raise
        finally:
            if pending:
                finished.set()
            for future in pending:
                future.cancel()
            if metrics is not None:
                metrics.read(
                    endpoint,
                    (monotonic() - received) * 1000,
                    hedged=hedged,
                    cut=cut,
                    hedge_eligible=self is not UNBOUNDED and _interactive.get(),
                )
            # A failed read's error holds this frame through its traceback, so a reference back
            # would keep what the callers read in memory until a garbage collection.
            primary = ready = result = future = failure = None


# Observe all clients, but never read Search's rollout flags for other clients.
UNBOUNDED = ReadPolicy.model_construct()
