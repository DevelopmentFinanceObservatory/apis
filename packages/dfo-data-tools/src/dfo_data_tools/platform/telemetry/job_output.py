"""What a one-off job prints when it fails: which error, where, and never a row's values.

A pydantic error quotes its input, and a `KeyError`, a JSON error or a failed conversion quotes
the value it read. A traceback ends with the same text. A Postgres error arrives with its names
alone, since `dfo_apis.stores.database.connection` drops its text as the driver reads it.

So a job states an error only through this module: the exception's type, its message, the names
of a Postgres error, the job's step, and the file, line and function names of the frames. The
message is left out where it can quote a value: a `ValueError` or a `LookupError` that Python or
a library raised, and any error whose message holds the text of such an error it was raised
from. A validation error is given by the kind of each failure, and a settings model's names the
settings too.

`job_entry` decorates the `main` of every job. While `main` runs, each log line's exceptions are
printed the same way, an exception that leaves `main` or a thread prints one `job_failed` line,
and the exit status of an uncaught exception stays 1. `tests/apis/maintenance/test_job_output.py` finds the
entry points in the code and fails when one goes without it, or when a job's module prints an
exception another way.

A job names the failing row only by an id that is neither personal nor a link: a dataset or a
version id. For a share, a component or a conversation, whose id opens it, it prints
`key_digest`, and an operator with database access finds the row with
`encode(sha256(convert_to(KEY_COLUMN, 'UTF8')), 'hex') LIKE 'DIGEST%'`, which can match two
shares, since a share's digest is short. The reports of `admin takedown`, `admin withdraw` and
`take-down-share` are the exception: they print the ids, because the operator passes them to the
next command or checks that their pages are gone. A migration has no key to print: the line
names the constraint, and the rows it refuses are those of the named table that fail
`pg_get_constraintdef`.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import sys
import threading
import traceback
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Literal, cast

from pydantic import ValidationError
from pydantic_settings import BaseSettings

# pg8000's keys of the names in a Postgres error. `M`, `D`, `W`, `q` and `p` can quote a row.
_NAME_KEYS = {"schema": "s", "table": "t", "column": "c", "constraint": "n"}
_STEP = "__job_step__"
# The packages whose own `ValueError` and `LookupError` classes write their messages for a reader.
_OURS = ("dfo_apis.", "dfo_data_tools.")
_MOST_CAUSES = 32

type KeyKind = Literal[
    "share", "component", "component_attempt", "composition", "page", "version", "pin", "account"
]
"""What an id names, by which `key_digest` picks its length."""


class JobRefusal(ValueError):
    """A job refuses its arguments, settings or inputs. Its message is printed, as a bare
    `ValueError`'s is not, so it names options, objects, ids and counts."""


def failure_fields(exc: BaseException) -> dict[str, str]:
    """The names a Postgres error states: `sqlstate`, `schema`, `table`, `column` and
    `constraint`, each present when the server sent it. Empty for any other exception."""
    if not exc.args or not isinstance(exc.args[0], dict):
        return {}
    sent = cast(Mapping[str, str], exc.args[0])
    if "C" not in sent:
        return {}
    names = {name: sent[key] for name, key in _NAME_KEYS.items() if key in sent}
    return {"sqlstate": sent["C"], **names}


def failure_text(exc: BaseException) -> str:
    """`exc` and what caused it, in one line. pg8000 raises each Postgres
    error from another that states the same names, which are printed once."""
    texts: list[str] = []
    stated: dict[str, str] = {}
    for error in _causes(exc):
        fields = failure_fields(error)
        if not fields or fields != stated:
            texts.append(_one_failure(error))
        stated = fields
    return ", caused by ".join(texts)


def failure_trace(exc: BaseException) -> str:
    """The traceback of `exc` and its causes, the first cause first as Python prints them, with
    each message replaced by the error's `failure_text` and each frame given as its file, line
    and function, without its source line."""
    return "\n\n".join(
        "Traceback (most recent call last):\n"
        + "".join(
            f'  File "{frame.filename}", line {frame.lineno}, in {frame.name}\n'
            for frame in traceback.extract_tb(error.__traceback__)
        )
        + _one_failure(error)
        for error in reversed(list(_causes(exc)))
    )


def key_digest(kind: KeyKind, key: str) -> str:
    """The start of the SHA-256 of `key`, the id of a `kind`: a name for a row whose key opens
    it. A share's id has 62**8 values, few enough to hash them all, and the share route is
    public, so a reader could request every id a digest leaves. A share's digest therefore keeps
    4 hex digits, which about 3.3 billion ids share. Any other kind's keeps 16."""
    return hashlib.sha256(key.encode()).hexdigest()[: 4 if kind == "share" else 16]


@contextmanager
def job_step(step: str) -> Generator[None]:
    """Name what the job was doing in the failure text of an exception the block raises. The
    innermost step is the one named."""
    try:
        yield
    except Exception as exc:
        if not hasattr(exc, _STEP):
            setattr(exc, _STEP, step)
        raise


def job_entry[**P](main: Callable[P, int]) -> Callable[P, int]:
    """Run a job's `main` with every exception printed through this module."""

    @functools.wraps(main)
    def run(*args: P.args, **kwargs: P.kwargs) -> int:
        with _safe_output():
            try:
                return main(*args, **kwargs)
            except Exception as exc:
                _print_failure(exc)
                return 1

    run.__dict__["is_job_entry"] = True
    return run


def _one_failure(exc: BaseException) -> str:
    text = type(exc).__name__
    if step := getattr(exc, _STEP, None):
        text += f" step={step!r}"
    if fields := failure_fields(exc):
        return f"{text} {' '.join(f'{name}={value}' for name, value in fields.items())}"
    if isinstance(exc, ValidationError):
        return f"{text}: {_validation_reasons(exc)}"
    message = str(exc)
    if not message or any(
        _quotes_its_input(link) and str(link) in message for link in _raised_from(exc)
    ):
        return text
    return f"{text}: {message}"


def _quotes_its_input(exc: BaseException) -> bool:
    return isinstance(exc, (ValueError, LookupError)) and not type(exc).__module__.startswith(_OURS)


def _raised_from(exc: BaseException) -> Iterator[BaseException]:
    """`exc` and each error it was raised from or while handling, `from None` included, since
    the message can hold that error's text all the same."""
    link: BaseException | None = exc
    seen: set[int] = set()
    while link is not None and id(link) not in seen:
        seen.add(id(link))
        yield link
        link = link.__cause__ or link.__context__


def _validation_reasons(exc: ValidationError) -> str:
    """Each error's kind. A settings model's errors also name the setting, which is a field or a
    variable name. Another model's location can include a key read from a row."""
    settings = exc.title in _settings_models(BaseSettings)
    return f"{exc.title} " + "; ".join(
        f"{'.'.join(map(str, error['loc']))} {error['type']}" if settings else error["type"]
        for error in exc.errors(include_input=False, include_url=False, include_context=False)
    )


def _settings_models(model: type) -> set[str]:
    return {
        name for sub in model.__subclasses__() for name in (sub.__name__, *_settings_models(sub))
    }


def _causes(exc: BaseException) -> Iterator[BaseException]:
    """`exc`, its group's members, then what caused them, each once and at most `_MOST_CAUSES`."""
    pending: list[BaseException | None] = [exc]
    seen: set[int] = set()
    while pending and len(seen) < _MOST_CAUSES:
        error = pending.pop(0)
        if error is None or id(error) in seen:
            continue
        seen.add(id(error))
        yield error
        if isinstance(error, BaseExceptionGroup):
            pending += error.exceptions
        pending.append(
            error.__cause__ or (None if error.__suppress_context__ else error.__context__)
        )


def _print_failure(exc: BaseException) -> None:
    print(
        json.dumps(
            {
                "event": "job_failed",
                "severity": "ERROR",
                "error": failure_text(exc),
                "stack_trace": failure_trace(exc),
            }
        ),
        file=sys.stderr,
    )


class _JobFormatter(logging.Formatter):
    """A record's message, with each exception among its arguments and its `exc_info` replaced by
    this module's text."""

    def format(self, record: logging.LogRecord) -> str:
        message = str(_shown(record.msg))
        args: Any = record.args
        if isinstance(args, Mapping):
            message %= {name: _shown(arg) for name, arg in args.items()}
        elif args:
            message %= tuple(_shown(arg) for arg in args)
        entry = {
            "severity": record.levelname,
            "message": message,
            "logger": record.name,
        }
        if record.exc_info and record.exc_info[1] is not None:
            entry["stack_trace"] = failure_trace(record.exc_info[1])
        return json.dumps(entry)


def _shown(arg: object) -> object:
    return failure_text(arg) if isinstance(arg, BaseException) else arg


class _StderrHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """A `WARNING` handler, as `logging.lastResort` is, on the current `sys.stderr`."""

    def __init__(self) -> None:
        super().__init__(sys.stderr)
        self.setLevel(logging.WARNING)
        self.setFormatter(_JobFormatter())

    def handleError(self, record: logging.LogRecord) -> None:
        """A record that does not format is named, since `logging` would print its arguments."""
        print(
            json.dumps(
                {"severity": "ERROR", "message": "a log line failed", "logger": record.name}
            ),
            file=sys.stderr,
        )


@contextmanager
def _safe_output() -> Generator[None]:
    root = logging.getLogger()
    handler = _StderrHandler()
    thread_hook, unraisable_hook = threading.excepthook, sys.unraisablehook

    def in_thread(args: threading.ExceptHookArgs) -> None:
        if args.exc_value is not None:
            _print_failure(args.exc_value)

    def unraisable(args: sys.UnraisableHookArgs) -> None:
        if args.exc_value is not None:
            _print_failure(args.exc_value)

    root.addHandler(handler)
    threading.excepthook, sys.unraisablehook = in_thread, unraisable
    try:
        yield
    finally:
        threading.excepthook, sys.unraisablehook = thread_hook, unraisable_hook
        root.removeHandler(handler)


__all__ = [
    "JobRefusal",
    "KeyKind",
    "failure_fields",
    "failure_text",
    "failure_trace",
    "job_entry",
    "job_step",
    "key_digest",
]
