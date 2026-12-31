"""One completion record, including streamed work and reads in copied contexts."""

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from uuid import uuid4

INSTANCE_ID = uuid4().hex


@dataclass(slots=True)
class RequestMetrics:
    started: float = field(default_factory=monotonic)
    fields: dict[str, object] = field(default_factory=dict)
    reads: list[dict[str, object]] = field(default_factory=list)
    lock: Lock = field(default_factory=Lock)
    omitted: int = 0

    def mark(self, name: str) -> None:
        self.fields.setdefault(name, round((monotonic() - self.started) * 1000))

    def read(
        self,
        endpoint: str,
        milliseconds: float,
        *,
        hedged: bool,
        cut: bool,
    ) -> None:
        # Keep even a large member walk below Cloud Logging's entry size limit.
        with self.lock:
            if len(self.reads) >= 1000:
                self.omitted += 1
                return
            self.reads.append(
                {
                    "endpoint": endpoint,
                    "latency_ms": round(milliseconds, 2),
                    "hedged": hedged,
                    "cut": cut,
                }
            )


current_metrics: ContextVar[RequestMetrics | None] = ContextVar("request_metrics", default=None)


@dataclass(slots=True)
class ReadAttempt:
    hedged: bool = False


@contextmanager
def timed_read(endpoint: str, *, cut_by: type[Exception] = TimeoutError) -> Generator[ReadAttempt]:
    """Record the block as one read of `endpoint` on the request's metrics, if it has any. The
    read counts as cut when the block raises `cut_by`, the error its deadline ends it with."""
    metrics = current_metrics.get()
    attempt = ReadAttempt()
    if metrics is None:
        yield attempt
        return
    start = monotonic()
    cut = False
    try:
        yield attempt
    except cut_by:
        cut = True
        raise
    finally:
        metrics.read(endpoint, (monotonic() - start) * 1000, hedged=attempt.hedged, cut=cut)
