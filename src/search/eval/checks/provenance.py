"""``provenance``: the Data Commons and provenance dcid the answer's facets name.

Reads ``resolved.facets.provenance.data_commons.id`` and ``resolved.facets.provenance.ref``,
and for ``bound`` the state of ``definition.identity.facets.provenance``: a value binding is
bound, and an omitted facet is unbound. Each family names its provenance, which a status
block's ``provenance`` replaces when it names an origin or dataset. A block naming only
``bound`` adds it to the family's. A family passes when its measure, scored as the ``measure`` check scores
it (``measure.match_measure``), passes on the answers that include its provenance. Measure and
provenance therefore pass on one family and, on a candidates part, on the same candidates.
A family whose slots or dataset are unconfirmed reads unverifiable. When the measure check
fails every family, each answer is compared with every family's provenance. A part with no spec,
such as an unsupported part, has no resolved facets, so the check is n/a there. A block
with a ``provenance`` and no ``measure`` needs one answer including it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.eval.cases import MeasureForm, Provenance, StatusExpect
from search.eval.checks.answers import Answer, answers, over_answers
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
from search.eval.checks.measure import _native_form, match_measure
from search.eval.checks.native import dataset_ids


def match_provenance(expected: Provenance, answer: Answer, ctx: ScoreContext) -> Result:
    """Whether ``answer``'s provenance facet is ``expected``'s origin and dataset."""
    if not answer.is_spec:
        return NA
    if expected.origin is not None:
        origin = answer.read("resolved.facets.provenance.data_commons.id", ctx)
        if origin != expected.origin:
            return fail(f"provenance origin: got {origin!r}, expected {expected.origin!r}")
    if expected.dataset is not None:
        if unconfirmed(expected.dataset):
            return unverifiable("provenance dataset is unconfirmed")
        ref = answer.read("resolved.facets.provenance.ref", ctx)
        if ref != expected.dataset:
            return fail(f"provenance dataset: got {ref!r}, expected {expected.dataset!r}")
    if expected.bound is not None:
        bound = answer.identity("facets.provenance.state", ctx) == "value"
        if bound != expected.bound:
            return fail(f"provenance bound: got {bound}, expected {expected.bound}")
    return PASS


def _expected(block: Provenance | None, family: Provenance | None) -> Provenance | None:
    """What a form's answers must include: the block's provenance when it names an origin or
    dataset, else the family's, with the block's ``bound`` either way."""
    if block is None:
        return family
    if block.names_source or family is None:
        return block
    return family.model_copy(update={"bound": block.bound})


def _family(
    form: MeasureForm, expected: Provenance, part: PartView, found: list[Answer], ctx: ScoreContext
) -> Result:
    """The family's measure, scored as ``measure`` scores it, on the answers that include the
    family's provenance."""
    carried = [(answer, match_provenance(expected, answer, ctx)) for answer in found]
    carriers = [(answer, r) for answer, r in carried if r.verdict != Verdict.FAIL]
    if not carriers:
        return any_of(r for _, r in carried)
    # One family's provenance reads the same on every carrier: pass, or unverifiable when
    # its dataset is unconfirmed.
    measured = match_measure(form, part, [answer for answer, _ in carriers], ctx)
    where = expected.dataset if isinstance(expected.dataset, str) else expected.origin
    return all_of([carriers[0][1], measured.at(f"on the answers from {where}")])


@register_part("provenance")
def provenance(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    """The answer includes the provenance its expectation names."""
    if ctx.api_version == 2:
        return _native_provenance(block, part, ctx)
    if block.measure is None:
        if (expected := block.provenance) is None:
            return NA
        return over_answers(
            part, ctx, lambda answer: match_provenance(expected, answer, ctx), reading=True
        )
    families = [
        (form, p)
        for form in block.measure.forms
        if (p := _expected(block.provenance, form.provenance)) is not None
    ]
    found = answers(part, ctx)
    if not families or not any(answer.is_spec for answer in found):
        return NA
    matched = [
        (form, p)
        for form, p in families
        if match_measure(form, part, found, ctx).verdict != Verdict.FAIL
    ]
    if matched:
        return any_of(_family(form, p, part, found, ctx) for form, p in matched)
    return over_answers(
        part,
        ctx,
        lambda answer: any_of(match_provenance(p, answer, ctx) for _, p in families),
        reading=True,
    )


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

        def score(source: Provenance) -> Result:
            checks = []
            if source.dataset is not None or source.origin is not None:
                if len(sources) != 1:
                    checks.append(unverifiable("provenance: served source is not uniquely stated"))
                else:
                    (node,) = sources
                    if source.dataset is not None:
                        if unconfirmed(source.dataset):
                            checks.append(unverifiable("provenance dataset is unconfirmed"))
                        elif node != source.dataset:
                            checks.append(
                                fail(
                                    f"provenance dataset: got {node!r}, expected {source.dataset!r}"
                                )
                            )
                    if source.origin is not None:
                        origin = _declared_origin(node, ctx.catalogue)
                        if origin is None:
                            checks.append(
                                unverifiable("provenance: origin is not in the bound catalogue")
                            )
                        elif origin != source.origin:
                            checks.append(
                                fail(
                                    f"provenance origin: got {origin!r}, expected {source.origin!r}"
                                )
                            )
            if source.bound is not None:
                facets = definition.get("facets", {})
                if not isinstance(facets, Mapping):
                    checks.append(unverifiable("provenance: invalid facets"))
                elif isinstance(facets.get("provenance"), str) != source.bound:
                    checks.append(fail("provenance bound state differs"))
            return all_of(checks) if checks else PASS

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
