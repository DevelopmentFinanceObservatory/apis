"""Assembler refusals."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dfo_data_tools.assembler.core.ports import (
    StructuralView,
)
from dfo_data_tools.platform.wire.codes import RegisteredLimitName

__all__ = [
    "AssemblerRefusal",
    "BindingInvalid",
    "ConstraintViolation",
    "ReleaseMismatch",
    "ResourceExhausted",
    "RevisionNotFound",
    "SchemaInvalid",
    "escape_pointer_segment",
    "pointer_from_path",
]


def escape_pointer_segment(segment: str) -> str:
    return segment.replace("~", "~0").replace("/", "~1")


def pointer_from_path(path: Sequence[object]) -> str:
    """`"/"` for an empty path."""
    if not path:
        return "/"
    return "/" + "/".join(escape_pointer_segment(str(segment)) for segment in path)


class AssemblerRefusal(Exception):
    """Base for every refusal below.

    `pointer` names a field of the submitted intent, so a check on the component subtree translates
    its pointer. A `SchemaInvalid` on minted output points into the minted envelope instead.
    """

    def __init__(self, *, pointer: str, detail: str) -> None:
        self.pointer = pointer
        self.detail = detail
        super().__init__(detail)


class BindingInvalid(AssemblerRefusal):
    """Selector resolution failed against the frame."""

    def __init__(
        self,
        *,
        pointer: str,
        dimension: str,
        legal_values: tuple[str, ...],
        truncated: bool,
        detail: str,
        structural_view: StructuralView | None = None,
        labels: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(pointer=pointer, detail=detail)
        self.dimension = dimension
        self.legal_values = legal_values
        self.truncated = truncated
        self.structural_view = structural_view
        self.labels = labels if labels is not None else {}


class ResourceExhausted(AssemblerRefusal):
    """`limit_name` is a name in the spec-kit limit registry (`RegisteredLimitName`)."""

    def __init__(self, *, pointer: str, limit_name: RegisteredLimitName, detail: str) -> None:
        super().__init__(pointer=pointer, detail=detail)
        self.limit_name = limit_name


class SchemaInvalid(AssemblerRefusal):
    """The intent, or the envelope minted from it, fails its catalogue schema."""

    def __init__(
        self,
        *,
        pointer: str,
        detail: str,
        minimal_intent: Mapping[str, object] | None = None,
        legal_fields: tuple[str, ...] | None = None,
    ) -> None:
        if (minimal_intent is None) == (legal_fields is None):
            msg = "SchemaInvalid takes exactly one of minimal_intent or legal_fields"
            raise TypeError(msg)
        super().__init__(pointer=pointer, detail=detail)
        self.minimal_intent = minimal_intent
        self.legal_fields = legal_fields


class ConstraintViolation(AssemblerRefusal):
    """A blocking catalogue constraint failed."""

    def __init__(self, *, constraint_id: str, pointer: str, detail: str, fix: str) -> None:
        super().__init__(pointer=pointer, detail=detail)
        self.constraint_id = constraint_id
        self.fix = fix


class ReleaseMismatch(Exception):
    """A write would move a newer head back to an older release, or a stored payload differs from
    its release schema.
    """

    def __init__(self, *, catalog_version: str, detail: str) -> None:
        self.catalog_version = catalog_version
        self.detail = detail
        super().__init__(detail)


class RevisionNotFound(Exception):
    """No such revision. The log message leaves out the component id, since the id opens the
    component. `detail` names it.
    """

    def __init__(self, *, component_id: str, revision: int, detail: str) -> None:
        self.component_id = component_id
        self.revision = revision
        self.detail = detail
        super().__init__(f"the component has no revision {revision}")
