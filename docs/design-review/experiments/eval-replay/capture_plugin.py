"""Pytest plugin: capture what the offline corpus test produces, without editing tests.

Load with `-p capture_plugin` and this directory on PYTHONPATH. Set CAPTURE_OUT to a
JSONL path. For every test in tests/eval/test_corpus_offline.py it writes one record:

- nodeid
- events: every streamed event, serialised by pydantic (`model_dump(mode="json")`)
- llm: each FakeLLM call in call order: fixture key, schema, sha1 of the raw system prompt
- graph: each FakeGraph call in call order: method and a sha1 of its canonical arguments
- sdmx: each FakeSdmxClient call, the same way
- materialise: each request URL the materialise SDMX double received

It patches names in the test module and the fake classes in process only.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import os
import threading
from typing import Any

_LOCK = threading.Lock()
_CURRENT: dict[str, Any] = {}
_SEEN_SYSTEMS: set[str] = set()


def _canon(value: Any) -> Any:
    """A JSON-able, order-preserving view of call arguments (sets are sorted)."""
    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(mode="json")
        except Exception:
            return repr(value)
    if isinstance(value, dict):
        return {str(k): _canon(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canon(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_canon(v) for v in value), key=lambda x: json.dumps(x, sort_keys=True))
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "__dataclass_fields__"):
        return {f: _canon(getattr(value, f)) for f in value.__dataclass_fields__}
    return repr(value)


def _sorted(value: Any) -> Any:
    """`value` with every list sorted, recursively."""
    if isinstance(value, dict):
        return {k: _sorted(v) for k, v in value.items()}
    if isinstance(value, list):
        return sorted((_sorted(v) for v in value), key=lambda x: json.dumps(x, sort_keys=True))
    return value


def _note(kind: str, entry: dict) -> None:
    with _LOCK:
        if _CURRENT:
            _CURRENT.setdefault(kind, []).append(entry)


def _wrap_method(cls: type, name: str, kind: str) -> None:
    original = getattr(cls, name)
    if getattr(original, "_captured", False):
        return

    if inspect.iscoroutinefunction(original):

        @functools.wraps(original)
        async def awrapper(self, *args, **kwargs):
            _record_call(kind, name, args, kwargs)
            return await original(self, *args, **kwargs)

        awrapper._captured = True  # type: ignore[attr-defined]
        setattr(cls, name, awrapper)
        return

    @functools.wraps(original)
    def wrapper(self, *args, **kwargs):
        _record_call(kind, name, args, kwargs)
        return original(self, *args, **kwargs)

    wrapper._captured = True  # type: ignore[attr-defined]
    setattr(cls, name, wrapper)


def _record_call(kind: str, name: str, args: tuple, kwargs: dict) -> None:
    kwargs = {k: v for k, v in kwargs.items() if k != "deadline"}
    canonical = json.dumps(
        {"m": name, "a": _canon(list(args)), "k": _canon(kwargs)},
        sort_keys=True,
        default=repr,
    )
    sorted_canonical = json.dumps(
        {"m": name, "a": _sorted(_canon(list(args))), "k": _sorted(_canon(kwargs))},
        sort_keys=True,
        default=repr,
    )
    _note(
        kind,
        {
            "m": name,
            "digest": hashlib.sha1(canonical.encode()).hexdigest()[:16],
            # The same arguments with every list sorted, as tests/engine/_request_log.py keys them.
            "digest_sorted": hashlib.sha1(sorted_canonical.encode()).hexdigest()[:16],
            "args": canonical[:300],
        },
    )


def _install() -> None:
    import tests.eval.test_corpus_offline as mod
    from tests.engine._fake_sdmx import FakeSdmxClient

    # FakeLLM: note the key it looks up, in call order.
    from tests.fixtures import FakeGraph, FakeLLM, _recorded_system
    from tests.fixtures.keys import fixture_key

    original_generate = FakeLLM.generate_structured
    if not getattr(original_generate, "_captured", False):

        async def generate_structured(self, *, prompt, system, schema):
            key = fixture_key(schema, _recorded_system(system), prompt)
            _note(
                "llm",
                {
                    "key": key,
                    "schema": schema.__name__,
                    "raw_system_sha1": hashlib.sha1(system.encode()).hexdigest()[:12],
                    "hit": key in self._responses,
                    "prompt_chars": len(prompt),
                    "system_chars": len(system),
                    "bytes": len(json.dumps(self._responses.get(key)))
                    if key in self._responses
                    else 0,
                },
            )
            prompts_out = os.environ.get("CAPTURE_PROMPTS")
            if prompts_out:
                with _LOCK, open(prompts_out, "a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "nodeid": _CURRENT.get("nodeid"),
                                "key": key,
                                "system_sha1": hashlib.sha1(system.encode()).hexdigest(),
                                "system": None if system in _SEEN_SYSTEMS else system,
                                "prompt": prompt,
                            }
                        )
                        + "\n"
                    )
                    _SEEN_SYSTEMS.add(system)
            return await original_generate(self, prompt=prompt, system=system, schema=schema)

        generate_structured._captured = True  # type: ignore[attr-defined]
        FakeLLM.generate_structured = generate_structured

    for cls, kind in ((FakeGraph, "graph"), (FakeSdmxClient, "sdmx")):
        for name, member in list(vars(cls).items()):
            if name.startswith("_") or not callable(member):
                continue
            if isinstance(member, (staticmethod, classmethod, property)):
                continue
            if name in {"generation_stamp", "source_key"}:
                continue
            _wrap_method(cls, name, kind)

    original_events = mod.offline_events

    def offline_events(*args, **kwargs):
        events = original_events(*args, **kwargs)
        with _LOCK:
            _CURRENT["events"] = [_dump_event(e) for e in events]
        return events

    mod.offline_events = offline_events

    original_double = mod.build_materialise_double

    def build_materialise_double(*args, **kwargs):
        graph, sdmx, requests = original_double(*args, **kwargs)
        with _LOCK:
            _CURRENT["_materialise_requests"] = requests
        return graph, sdmx, requests

    mod.build_materialise_double = build_materialise_double


def _dump_event(event: Any) -> Any:
    if hasattr(event, "model_dump"):
        return {"type": type(event).__name__, **event.model_dump(mode="json")}
    return {"type": type(event).__name__, "repr": repr(event)}


def pytest_collection_finish(session) -> None:
    _install()


def pytest_runtest_setup(item) -> None:
    with _LOCK:
        _CURRENT.clear()
        _CURRENT["nodeid"] = item.nodeid


def pytest_runtest_teardown(item, nextitem) -> None:
    out = os.environ.get("CAPTURE_OUT")
    with _LOCK:
        record = dict(_CURRENT)
        _CURRENT.clear()
    if not out or "nodeid" not in record:
        return
    requests = record.pop("_materialise_requests", None) or []
    record["materialise"] = [str(r.url) for r in requests]
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True, default=repr) + "\n")
