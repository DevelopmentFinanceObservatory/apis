"""What a failing job prints: which error and where, never a row's values.

Exception messages and tracebacks can quote the value that failed, so a job states an error only
through this module, and `job_entry` decorates every job's `main`. A job names a failing row by a
dataset or version id; for a share, component or conversation, whose id opens it, it prints
`key_digest`. Match it with `encode(sha256(convert_to(KEY_COLUMN, 'UTF8')), 'hex') LIKE 'DIGEST%'`.
The `admin takedown`, `admin withdraw` and `take-down-share` reports print ids for the operator.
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

# pg8000's other keys, `M`, `D`, `W`, `q` and `p`, can quote a row.
_NAME_KEYS = {"schema": "s", "table": "t", "column": "c", "constraint": "n"}
_STEP = "__job_step__"
# Their `ValueError` and `LookupError` classes write messages for a reader.
_OURS = ("dfo_apis.", "dfo_data_tools.")
_MOST_CAUSES = 32

type KeyKind = Literal[
    "share", "component", "component_attempt", "composition", "page", "version", "pin", "account"
]


class JobRefusal(ValueError):
    """Its message is printed, unlike a bare `ValueError`'s, so it names only options, objects, ids
    and counts.
    """


def failure_fields(exc: BaseException) -> dict[str, str]:
    if not exc.args or not isinstance(exc.args[0], dict):
        return {}
    sent = cast(Mapping[str, str], exc.args[0])
    if "C" not in sent:
        return {}
    names = {name: sent[key] for name, key in _NAME_KEYS.items() if key in sent}
    return {"sqlstate": sent["C"], **names}


def failure_text(exc: BaseException) -> str:
    """pg8000 raises each Postgres error from another with the same names, printed once."""
    texts: list[str] = []
    stated: dict[str, str] = {}
    for error in _causes(exc):
        fields = failure_fields(error)
        if not fields or fields != stated:
            texts.append(_one_failure(error))
        stated = fields
    return ", caused by ".join(texts)


def failure_trace(exc: BaseException) -> str:
    """Messages are replaced by `failure_text`, and frames have no source line."""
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
    """A share has few enough ids to hash them all and the route is public, so its digest is short
    enough that many ids share it.
    """
    return hashlib.sha256(key.encode()).hexdigest()[: 4 if kind == "share" else 16]


@contextmanager
def job_step(step: str) -> Generator[None]:
    """The innermost step is the one named."""
    try:
        yield
    except Exception as exc:
        if not hasattr(exc, _STEP):
            setattr(exc, _STEP, step)
        raise


def job_entry[**P](main: Callable[P, int]) -> Callable[P, int]:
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
    """`from None` included, since the message can still hold that error's text."""
    link: BaseException | None = exc
    seen: set[int] = set()
    while link is not None and id(link) not in seen:
        seen.add(id(link))
        yield link
        link = link.__cause__ or link.__context__


def _validation_reasons(exc: ValidationError) -> str:
    """Only a settings model's errors name the setting; another model's location can be a key from a
    row.
    """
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
    def __init__(self) -> None:
        super().__init__(sys.stderr)
        self.setLevel(logging.WARNING)
        self.setFormatter(_JobFormatter())

    def handleError(self, record: logging.LogRecord) -> None:
        """Names the record, since `logging` would print its arguments."""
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
