"""Citation lines and `cite` blocks.

A citation's identity is evidence fixed at mint; its names are today's words.
"""

from __future__ import annotations

import datetime
from collections.abc import Sequence

from dfo_descriptions import MAX_CITE_TEXT_LENGTH

from dfo_data_tools.description.records.facts import DescriptionRecord, SourceEvidence
from dfo_data_tools.description.records.steps import Step
from dfo_data_tools.description.records.stored import clipped
from dfo_data_tools.description.text.blocks import (
    UNNAMED_SOURCE,
    Wire,
    Words,
    source_name,
    version_link,
)
from dfo_data_tools.platform.vocabulary.publisher import DFO_NAME

FIGURE_CHANGING_OPS: frozenset[str] = frozenset(
    {
        "sum",
        "quotient",
        "share",
        "growth",
        "rank",
        "aggregate",
        "compare",
        "sum_variables",
        "convert",
        "change",
    }
)
"""Step operations whose output has figures the source did not publish."""

FIGURE_PRESERVING_OPS: frozenset[str] = frozenset(
    {
        "retrieve",
        "filter",
        "join",
        "source_step",
        "choose_source",
        "continue_series",
        "select",
        "state_unit",
    }
)
"""Step operations that leave every value as published."""


def citation_line(
    *, retrieved: datetime.date | None, sources: Sequence[str], processed: bool = False
) -> str:
    """The citation line: the first publishers and the retrieval year, then the DFO as the route.

    `processed` says the DFO changed the numbers.
    """
    year = "" if retrieved is None else f" ({retrieved.year})"
    if not sources:
        line = f"{DFO_NAME}{year}"
    else:
        route = "processed by" if processed else "via"
        line = f"{join_sources(sources)}{year}, {route} the {DFO_NAME}"
    return clipped(line, limit=MAX_CITE_TEXT_LENGTH)


def figures_processed(*, version_id: str, steps: Sequence[Step]) -> bool:
    """True when the DFO computed the version or a known step changed its figures."""
    return version_id.startswith("ops_") or any(step.op in FIGURE_CHANGING_OPS for step in steps)


def join_sources(names: Sequence[str]) -> str:
    first = next((n for n, name in enumerate(names) if name == UNNAMED_SOURCE), None)
    return join_names(
        [name for n, name in enumerate(names) if name != UNNAMED_SOURCE or n == first]
    )


def join_names(names: Sequence[str]) -> str:
    if len(names) < 2:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def cite(
    record: DescriptionRecord,
    words: Words,
    *,
    title: str,
    composed: bool,
    retrieved: datetime.date | None,
    sources: Sequence[SourceEvidence] | None = None,
    steps: Sequence[Step] = (),
) -> Wire:
    """The `cite` block of a version: title, citation line, identity, retrieval date and links."""
    cited = record.evidence.title
    if cited is None and record.computed is not None and composed:
        cited = title
    if cited is None:
        words.gap("cite.title")
    if retrieved is None:
        words.gap("cite.retrieved")
    block: Wire = {"title": cited or title}
    if record.computed is not None:
        inputs = [
            words.input_ref(version, f"cite.inputs.{n}")
            for n, version in enumerate(record.computed.inputs)
        ]
        block["text"] = citation_line(
            retrieved=retrieved,
            sources=[source_name(source, words) for source in sources]
            if sources
            else [item["label"] for item in inputs],
            processed=True,
        )
    else:
        inputs = None
        block["text"] = citation_line(
            retrieved=retrieved,
            sources=[
                source_name(source, words)
                for source in (record.evidence.sources if sources is None else sources)
            ],
            processed=figures_processed(version_id=record.id, steps=[*record.known_steps, *steps]),
        )
    block |= {
        "id": record.id,
        "content_version": record.content_version,
        **({} if retrieved is None else {"retrieved": retrieved.isoformat()}),
        "data": version_link(record.id, record.content_version),
    }
    if inputs is not None:
        block["inputs"] = inputs
    return block
