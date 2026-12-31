"""``provenance``: the Data Commons and provenance dcid the answer's source names.

Reads the one ``source`` the part names as served or provider reported
(``parts[].names[].{node,kind,origin}``), its Data Commons from the bound catalogue, and for
``bound`` whether ``facets.provenance`` of the dataset's stored definition is a value. Each
family names its provenance, which a status block's ``provenance`` replaces when it names an
origin or dataset. A block naming only ``bound`` adds it to the family's. A family passes when
its measure, scored as the ``measure`` check scores it (``measure._native_form``), passes and
the source is its provenance, so measure and provenance pass on one family. A family whose
slots or dataset are unconfirmed reads unverifiable. When the measure check fails every
family, the source is compared with every family's provenance. A candidates or unsupported part
attributes no source, so the check is unverifiable there. A block with a ``provenance`` and no
``measure`` needs the source alone.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.eval.cases import Provenance, StatusExpect
from search.eval.checks.base import (
    NA,
    PASS,
    READ_ERRORS,
    PartView,
    Result,
    ScoreContext,
    Verdict,
    all_of,
    any_of,
    fail,
    infra_error,
    register_part,
    unconfirmed,
    unverifiable,
)
from search.eval.checks.measure import _native_form
from search.eval.checks.native import dataset_ids


def _expected(block: Provenance | None, family: Provenance | None) -> Provenance | None:
    """What a form's answers must include: the block's provenance when it names an origin or
    dataset, else the family's, with the block's ``bound`` either way."""
    if block is None:
        return family
    if block.names_source or family is None:
        return block
    return family.model_copy(update={"bound": block.bound})


@register_part("provenance")
def provenance(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    """The answer includes the provenance its expectation names."""
    return _native_provenance(block, part, ctx)


def _declared_origin(node: str, catalogue: Any) -> str | None:
    """Use a direct row or every declared component/member with one agreed origin."""
    if catalogue is None:
        return None
    if (row := catalogue.provenance(node)) is not None:
        return row.data_commons.id
    index = get_index()
    composite = index.composite(node)
    if composite is not None:
        datasets = {component.dataset for component in composite.components}
    elif node in index.datasets:
        datasets = {node}
    else:
        return None
    if not datasets:
        return None
    members = {member for dataset in datasets for member in index.provenances_of(dataset)}
    if not members:
        return None
    rows = [catalogue.provenance(member) for member in members]
    if any(row is None for row in rows):
        return None
    origins = {row.data_commons.id for row in rows if row is not None}
    return next(iter(origins)) if len(origins) == 1 else None


def match_native_source(
    expected: Provenance, node: str | None, definition: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    """Whether `node`, the source a dataset serves, is `expected`'s dataset and origin, and
    whether its `definition` binds a source as `expected` says. `node` is None when the answer
    names no single source."""
    checks = []
    if node is None and (expected.dataset is not None or expected.origin is not None):
        checks.append(unverifiable("provenance: served source is not uniquely stated"))
    elif node is not None:
        if unconfirmed(expected.dataset):
            checks.append(unverifiable("provenance dataset is unconfirmed"))
        elif expected.dataset is not None and node != expected.dataset:
            checks.append(fail(f"provenance dataset: got {node!r}, expected {expected.dataset!r}"))
        if expected.origin is not None:
            origin = _declared_origin(node, ctx.catalogue)
            if origin is None:
                checks.append(unverifiable("provenance: origin is not in the bound catalogue"))
            elif origin != expected.origin:
                checks.append(
                    fail(f"provenance origin: got {origin!r}, expected {expected.origin!r}")
                )
    if expected.bound is not None:
        facets = definition.get("facets", {})
        if not isinstance(facets, Mapping):
            checks.append(unverifiable("provenance: invalid facets"))
        elif isinstance(facets.get("provenance"), str) != expected.bound:
            checks.append(fail(f"provenance bound: expected {expected.bound}"))
    return all_of(checks) if checks else PASS


def _native_provenance(block: StatusExpect, part: PartView, ctx: ScoreContext) -> Result:
    expected = block.provenance
    forms = (
        [(form, _expected(expected, form.provenance)) for form in block.measure.forms]
        if block.measure
        else []
    )
    families = [(form, source) for form, source in forms if source is not None]
    if expected is None and not families:
        return NA
    if part.status not in {"definite", "no_data"}:
        return unverifiable("provenance: the answer does not attribute sources to each candidate")
    ids = dataset_ids(part)
    if ctx.datasets is None or ids is None or len(ids) != 1:
        return unverifiable("provenance: dataset definition unavailable")
    try:
        dataset = ctx.datasets(ids[0])
        definition = dataset.get("definition")
        if dataset.get("kind") != "base" or not isinstance(definition, Mapping):
            return unverifiable("provenance: base definition unavailable")
        names = part.body.get("names", [])
        if not isinstance(names, list):
            return unverifiable("provenance: invalid names")
        sources = {
            name["node"]
            for name in names
            if isinstance(name, Mapping)
            and name.get("kind") == "source"
            and name.get("origin") in {"served", "provider_reported"}
            and isinstance(name.get("node"), str)
        }

        node = next(iter(sources)) if len(sources) == 1 else None

        def score(source: Provenance) -> Result:
            return match_native_source(source, node, definition, ctx)

        if not families:
            return score(expected) if expected is not None else NA
        measured = [
            (form, source, _native_form(form, [(ids[0], dataset)], part, ctx))
            for form, source in families
        ]
        matched = [
            (source, result) for _, source, result in measured if result.verdict != Verdict.FAIL
        ]
        if matched:
            return any_of(all_of([score(source), result]) for source, result in matched)
        return any_of(score(source) for _, source in families)
    except READ_ERRORS as exc:
        return infra_error(f"provenance: dataset read failed: {exc}")
