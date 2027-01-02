"""How a component names its sources.

A card with a description names a source by its dcid, a `description.sources[].ref`. One without
names it by the `src_` id of a `provenance.sources` entry.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import cast

from dfo_data_tools.assembler.core.errors import SchemaInvalid, pointer_from_path
from dfo_data_tools.assembler.mint.validate import COMPONENT_PATH

_SOURCE_REF = "source_ref"
_SOURCE_REFS = "source_refs"


def source_refs(value: object, pointer: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(value, Mapping):
        for key, item in cast("Mapping[str, object]", value).items():
            at = f"{pointer}/{key}"
            if key == _SOURCE_REF:
                yield at, cast(str, item)
            elif key == _SOURCE_REFS:
                for n, ref in enumerate(cast("Sequence[str]", item)):
                    yield f"{at}/{n}", ref
            else:
                yield from source_refs(item, at)
    elif isinstance(value, list):
        for n, item in enumerate(cast("list[object]", value)):
            yield from source_refs(item, f"{pointer}/{n}")


def renamed_source_refs(value: object, names: Mapping[str, str]) -> object:
    if isinstance(value, Mapping):
        renamed: dict[str, object] = {}
        for key, item in cast("Mapping[str, object]", value).items():
            if key == _SOURCE_REF:
                renamed[key] = names.get(cast(str, item), item)
            elif key == _SOURCE_REFS:
                renamed[key] = [names.get(ref, ref) for ref in cast("Sequence[str]", item)]
            else:
                renamed[key] = renamed_source_refs(item, names)
        return renamed
    if isinstance(value, list):
        return [renamed_source_refs(item, names) for item in cast("list[object]", value)]
    return value


def source_dcids(provenance: Mapping[str, object]) -> dict[str, str]:
    sources = cast("Sequence[Mapping[str, object]]", provenance.get("sources") or ())
    return {
        cast(str, source["id"]): cast(str, source["ref"]) for source in sources if "ref" in source
    }


def check_source_refs(envelope: Mapping[str, object]) -> None:
    """Refuse `envelope` when a component entry names no source the envelope lists.

    Raises:
        SchemaInvalid: at the first such entry.
    """
    description = cast("Mapping[str, object] | None", envelope.get("description"))
    if description is not None:
        listed = cast("Sequence[Mapping[str, object]]", description["sources"])
        named, where = {source.get("ref") for source in listed}, "description.sources[].ref"
    else:
        provenance = cast("Mapping[str, object]", envelope["provenance"])
        listed = cast("Sequence[Mapping[str, object]]", provenance.get("sources") or ())
        named, where = {source["id"] for source in listed}, "provenance.sources[].id"
    for pointer, ref in source_refs(envelope["component"], pointer_from_path(COMPONENT_PATH)):
        if ref not in named:
            raise SchemaInvalid(
                pointer=pointer,
                detail=f"resolved payload names source {ref!r}, which no {where} entry names",
                legal_fields=(),
            )
