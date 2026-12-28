"""One JSON object per log line on stdout, in the shape Cloud Logging parses.

uvicorn applies this once per process through `--log-config log-config.json`
(see the Dockerfile CMD), whose root handler is `stdout_handler`. Each line
includes `severity`, `message`, `logger`, and `time`. A line logged while a
request is in flight also includes `logging.googleapis.com/trace`, built from
the Cloud Trace ID that `dfo_data_tools.platform.web.app.trace_id_dispatch` binds, so Cloud
Logging groups the line under that request. A record logged with
`extra={JSON_FIELDS_ATTR: {...}}` has those keys merged into its entry as top-level
JSON fields (`dfo_data_tools.platform.wire.caller` logs one per request this way). `log_event` logs a
line whose fields name an `event`.

The trace resource names the Google Cloud project, read from the
`GOOGLE_CLOUD_PROJECT` environment variable. Without it the lines omit the
trace field and the handler logs one WARNING when uvicorn applies the config.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import traceback
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime

from dfo_data_tools.platform.telemetry.trace import get_cloud_trace_id

PROJECT_ENV = "GOOGLE_CLOUD_PROJECT"
TRACE_FIELD = "logging.googleapis.com/trace"
JSON_FIELDS_ATTR = "json_fields"

_messages_withheld: ContextVar[bool] = ContextVar("exception_messages_withheld", default=False)


@contextmanager
def withholding_exception_messages() -> Generator[None]:
    """Log each exception in the block, and in the tasks it starts, by its type and frames.
    An exception's message can quote the text it failed on: a validation error quotes its
    input, and a model client's error can quote the prompt."""
    token = _messages_withheld.set(True)
    try:
        yield
    finally:
        _messages_withheld.reset(token)


def _without_messages(exc: BaseException) -> str:
    """`exc`'s traceback, with those of its causes and a group's members, naming each
    exception's type in place of its message."""
    parts: list[str] = []
    seen: set[int] = set()
    waiting: list[BaseException | None] = [exc]
    while waiting:
        each = waiting.pop()
        if each is None or id(each) in seen:
            continue
        seen.add(id(each))
        frames = "".join(traceback.format_tb(each.__traceback__))
        name = f"{type(each).__module__}.{type(each).__qualname__}"
        parts.append(f"Traceback (most recent call last):\n{frames}{name}: message withheld")
        if isinstance(each, BaseExceptionGroup):
            waiting.extend(each.exceptions)
        waiting.append(each.__cause__ or (None if each.__suppress_context__ else each.__context__))
    return "\n\n".join(parts)


def log_event(
    logger: logging.Logger,
    level: int,
    event: str,
    /,
    *,
    exc_info: BaseException | None = None,
    **fields: object,
) -> None:
    """One `level` line on `logger` whose message is `event` and whose JSON entry includes
    `event` and `fields` as top-level fields, with `exc_info`'s traceback when given."""
    logger.log(
        level, event, exc_info=exc_info, extra={JSON_FIELDS_ATTR: {"event": event, **fields}}
    )


class JsonFormatter(logging.Formatter):
    """Format a record as one JSON object, with a traceback folded into `message`.

    Cloud Error Reporting reads a stack trace from the `message` field, so the
    traceback goes there and has no separate field. Inside `withholding_exception_messages`
    the traceback has no exception messages.
    """

    def __init__(self, *, project: str | None) -> None:
        super().__init__()
        self._project = project

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        if _messages_withheld.get():
            if record.exc_info and record.exc_info[1]:
                message = f"{message}\n{_without_messages(record.exc_info[1])}"
        else:
            if record.exc_info and not record.exc_text:
                record.exc_text = self.formatException(record.exc_info)
            if record.exc_text:
                message = f"{message}\n{record.exc_text}"
        if record.stack_info:
            message = f"{message}\n{self.formatStack(record.stack_info)}"
        entry = {
            **getattr(record, JSON_FIELDS_ATTR, {}),
            "severity": record.levelname,
            "message": message,
            "logger": record.name,
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
        }
        trace_id = get_cloud_trace_id()
        if self._project and trace_id:
            entry[TRACE_FIELD] = f"projects/{self._project}/traces/{trace_id}"
        return json.dumps(entry, default=str)


def stdout_handler() -> logging.Handler:
    """Build the stdout handler `log-config.json` installs on the root logger.

    Warns once, through the handler itself, when `GOOGLE_CLOUD_PROJECT` is
    unset, since no logger has a handler yet while `dictConfig` runs.
    """
    project = os.environ.get(PROJECT_ENV) or None
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter(project=project))
    if project is None:
        handler.handle(
            logging.LogRecord(
                name=__name__,
                level=logging.WARNING,
                pathname=__file__,
                lineno=0,
                msg="%s is unset, so log lines carry no %s field",
                args=(PROJECT_ENV, TRACE_FIELD),
                exc_info=None,
            )
        )
    return handler
