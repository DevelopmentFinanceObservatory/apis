"""A pytest plugin that records every spec1 identity document the apis code hashes or
canonicalises while a test selection runs. It edits no repository file.

It wraps, after collection, in every loaded module that holds them:
- `dfo_spec_kit.identity.spec_id_from_value` and `build_projection` (each document hashed),
- `code_index.members.canonical_identity` (the release-dependent rewrite before the hash),
  recording whether the rewrite changed the document.

Records go to the JSONL file named by the environment variable `IDV2_HARVEST_OUT`.

Run (from /home/user/apis):
  IDV2_HARVEST_OUT=/tmp/.../py_docs.jsonl PYTHONPATH=docs/design-review/experiments/identity-v2 \
    .venv/bin/python -m pytest -p harvest_plugin -q -x --no-header tests/spec_registry
"""

from __future__ import annotations

import json
import os
import sys
import threading

_OUT = os.environ.get("IDV2_HARVEST_OUT")
_LOCK = threading.Lock()
_CURRENT = {"test": None}


def _emit(record: dict) -> None:
    if not _OUT:
        return
    record["test"] = _CURRENT["test"]
    try:
        line = json.dumps(record, default=str)
    except (TypeError, ValueError):
        return
    with _LOCK, open(f"{_OUT}.{os.getpid()}", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _plain(value):
    try:
        return json.loads(json.dumps(value, default=str))
    except (TypeError, ValueError):
        return None


def _wrap_hash(name, original):
    def wrapper(value, *args, **kwargs):
        result = original(value, *args, **kwargs)
        _emit(
            {
                "hook": name,
                "document": _plain(value),
                "result": result if isinstance(result, str) else None,
            }
        )
        return result

    wrapper.__wrapped_idv2__ = True
    return wrapper


def _wrap_canonical(original):
    def wrapper(index, identity, *args, **kwargs):
        result = original(index, identity, *args, **kwargs)
        before = _plain(identity)
        after = _plain(result)
        stamp = getattr(index, "stamp", None)
        _emit(
            {
                "hook": "canonical_identity",
                "document": before,
                "canonical": after,
                "changed": before != after,
                "index_stamp": str(getattr(stamp, "exported_at", stamp))[:80],
            }
        )
        return result

    wrapper.__wrapped_idv2__ = True
    return wrapper


def _patch_all() -> None:
    from dfo_spec_kit import identity

    targets = {
        "spec_id_from_value": _wrap_hash("spec_id_from_value", identity.spec_id_from_value),
        "build_projection": _wrap_hash("build_projection", identity.build_projection),
    }
    try:
        from code_index import members

        targets["canonical_identity"] = _wrap_canonical(members.canonical_identity)
    except ImportError:
        pass
    originals = {
        "spec_id_from_value": identity.spec_id_from_value,
        "build_projection": identity.build_projection,
    }
    if "canonical_identity" in targets:
        from code_index import members

        originals["canonical_identity"] = members.canonical_identity
    for module in list(sys.modules.values()):
        if module is None:
            continue
        for attr, wrapper in targets.items():
            current = getattr(module, attr, None)
            if current is not None and current is originals[attr]:
                try:
                    setattr(module, attr, wrapper)
                except (AttributeError, TypeError):
                    pass


def pytest_collection_finish(session):
    _patch_all()


def pytest_runtest_setup(item):
    _CURRENT["test"] = item.nodeid
