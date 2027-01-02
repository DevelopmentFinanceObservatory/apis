"""SQLSTATE classification and safe summaries. Messages are omitted, since they may contain query
text or parameter values.
"""

from __future__ import annotations


def extract_sqlstate(exc: BaseException) -> str | None:
    if exc.args and isinstance(exc.args[0], dict):
        return exc.args[0].get("C")
    return None


# 42 is syntax or access, 22 invalid data, 23 constraint violation, 0A unsupported feature. All
# others are transient.
_PERMANENT_STORE_FAILURE_SQLSTATE_CLASSES = frozenset({"42", "22", "23", "0A"})


def store_failure_is_permanent(sqlstate: str | None) -> bool:
    """A missing SQLSTATE is transient."""
    if sqlstate is None:
        return False
    return sqlstate[:2] in _PERMANENT_STORE_FAILURE_SQLSTATE_CLASSES


def safe_diagnostics(exc: BaseException) -> str:
    cls = type(exc)
    qualified_name = f"{cls.__module__}.{cls.__qualname__}"
    sqlstate = extract_sqlstate(exc)
    return f"{qualified_name} sqlstate={sqlstate}" if sqlstate else qualified_name
