"""Maps a version's stored citation of a source to the bundle's `SourceProvenance`.

Both bundle producers cite from one stored shape (`CitationSource` in JSON mode), and nothing here
reads the graph.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, cast

from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    BASIS_MEASURES,
    BILATERAL_SOURCES,
)
from dfo_data_tools.materialise.download.bundle import (
    ChangeDoc,
    CompositeNote,
    Licence,
    ReleaseDoc,
    SourceDocumentation,
    SourceProvenance,
    TransformationDoc,
)

if TYPE_CHECKING:
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.indexes.code_index.model.types import ComponentRecipe, CompositeDeclaration


def composite_bundle_label(index: CodeIndex, composite: CompositeDeclaration) -> str:
    """The label, plus the `measure_noun` where a component table has the same label.

    The Search provenance facet and a bundle's provenance cells both use this name.
    """
    tables = {
        declared.label
        for recipe in composite.components
        if (declared := index.datasets.get(recipe.dataset)) is not None
    }
    if composite.label in tables:
        return f"{composite.label} {composite.measure_noun}"
    return composite.label


def composite_bundle_labels(index: CodeIndex) -> dict[str, str]:
    return {
        ref: composite_bundle_label(index, composite)
        for ref, composite in DECLARED_COMPOSITES.items()
    }


def composite_summary(index: CodeIndex, composite: CompositeDeclaration) -> str:
    """One sentence on what `composite` adds or reads, for a bundle reader.

    A component that binds its destinations to the bilateral side and the published total states
    what that counts, so one that adds an imputed share is not worded as the bilateral total.
    """
    shared = len(composite.components) == 1 and composite.components[0].destinations is not None
    phrases = [
        _component_phrase(index, recipe, reading=not shared) for recipe in composite.components
    ]
    joined = " and ".join(phrases)
    if composite.kind == "spliced":
        sentence = f"Joins {joined}"
    elif len(phrases) > 1:
        sentence = f"Adds {joined} for each provider, recipient and year"
    else:
        sentence = f"Reads {joined}"
    if shared and (reading := _destination_reading(composite.components[0])):
        sentence += f", counting {reading}"
    return sentence + "."


def _destination_reading(recipe: ComponentRecipe) -> str | None:
    if recipe.destinations is None:
        return None
    return next(
        (
            row.label
            for row in BILATERAL_SOURCES
            if row.dataset == recipe.dataset and recipe.bind.get(row.code_system) == row.code
        ),
        None,
    )


def _component_phrase(index: CodeIndex, recipe: ComponentRecipe, *, reading: bool) -> str:
    declared = index.datasets.get(recipe.dataset)
    table = declared.label if declared is not None else recipe.dataset
    qualifiers = [
        row.label if (row := index.code_by_dcid(code)) is not None else code
        for code in recipe.bind.values()
    ]
    if recipe.basis is not None:
        basis = next(
            (
                row.words
                for row in BASIS_MEASURES
                if (row.measured_property, row.netting_basis) == recipe.basis
            ),
            None,
        )
        if basis is not None:
            qualifiers.append(basis)
    phrase = f"{' as '.join(qualifiers)} from {table}" if qualifiers else table
    periods = recipe.periods
    if periods is not None and periods.first is not None and periods.last is not None:
        phrase += f" for {periods.first} to {periods.last}"
    elif periods is not None and periods.last is not None:
        phrase += f" for years to {periods.last}"
    elif periods is not None and periods.first is not None:
        phrase += f" for years from {periods.first}"
    if reading and (counted := _destination_reading(recipe)):
        phrase += f", counting {counted}"
    return phrase


def composite_notes(
    provenance_refs: Sequence[str | None], *, index: CodeIndex
) -> tuple[CompositeNote, ...]:
    return tuple(
        CompositeNote(
            ref=ref,
            label=composite_bundle_label(index, composite),
            summary=composite_summary(index, composite),
        )
        for ref in dict.fromkeys(provenance_refs)
        if ref is not None and (composite := DECLARED_COMPOSITES.get(ref)) is not None
    )


def source_provenance(ref: str, cited: Mapping[str, object] | None) -> SourceProvenance:
    """A ref the citation lacks, or an entry without a label, takes the ref as its name."""
    if cited is None:
        return SourceProvenance(ref=ref, name=ref)
    source = cast("Mapping[str, object] | None", cited.get("source"))
    documentation = cast("Mapping[str, object] | None", cited.get("documentation"))
    return SourceProvenance(
        ref=ref,
        name=str(cited.get("label") or ref),
        url=_text(cited, "url"),
        licence=Licence(
            type_id=_text(cited, "license_type"),
            label=_text(cited, "license"),
            url=_text(cited, "license_url"),
        ),
        documentation=(_source_documentation(documentation) if documentation is not None else None),
        publisher=_text(source, "label") if source is not None else None,
    )


def _source_documentation(documentation: Mapping[str, object]) -> SourceDocumentation:
    return SourceDocumentation(
        publisher=_text(documentation, "publisher"),
        description=_text(documentation, "description"),
        source_data_url=_text(documentation, "source_data_url"),
        attribution=_text(documentation, "attribution"),
        update_cadence=_text(documentation, "update_cadence"),
        last_update=_text(documentation, "last_update"),
        years_covered=_text(documentation, "years_covered"),
        granularity=_text(documentation, "granularity"),
        currencies=tuple(cast("Sequence[str]", documentation.get("currencies") or ())),
        transformation_log=tuple(
            TransformationDoc(
                title=cast(str, step["transformation"]), description=cast(str, step["description"])
            )
            for step in _entries(documentation, "transformation_log")
        ),
        version_history=tuple(
            ReleaseDoc(
                date=cast(str, release["date"]),
                title=cast(str, release["title"]),
                changes=tuple(
                    ChangeDoc(kind=cast(str, change["kind"]), note=cast(str, change["note"]))
                    for change in _entries(release, "changes")
                ),
            )
            for release in _entries(documentation, "version_history")
        ),
    )


def _text(entry: Mapping[str, object], key: str) -> str | None:
    return cast("str | None", entry.get(key))


def _entries(entry: Mapping[str, object], key: str) -> Sequence[Mapping[str, object]]:
    return cast("Sequence[Mapping[str, object]]", entry.get(key) or ())
