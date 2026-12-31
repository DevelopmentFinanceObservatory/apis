"""What the figures of a dataset count of a provider's aid: its bilateral flows, its core
contributions to multilateral organisations, or both."""

from __future__ import annotations

from collections.abc import Collection, Mapping

from dfo_data_tools.indexes.code_index.model.declarations import DATASETS
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    BILATERAL_SOURCES,
    DAC_ALL_RECIPIENTS,
    INCLUSIVE_SOURCES,
    PUBLISHED_PROVIDER_SCOPES,
    ProviderScope,
)

_COMPOSITE_SCOPES: Mapping[str, ProviderScope] = {
    **{source.composite: "inclusive" for source in INCLUSIVE_SOURCES},
    **{source.composite: "bilateral" for source in BILATERAL_SOURCES},
}
_BILATERAL_ROWS = frozenset(
    (dataset.id, word.measured_property)
    for dataset in DATASETS
    for word in dataset.stated_words
    if word.word == "bilateral" and not word.where
)
"""The tables whose every row of a measured property is a bilateral flow."""


def counted_provider_scope(
    dataset: str,
    *,
    provenance: str | None,
    measure: str | None,
    codes: Mapping[str, str],
    recipients: Collection[str],
) -> ProviderScope | None:
    """What the rows of the table `dataset` count, read from `provenance` where the definition pins
    one, `codes` its one code in each code system. `None` for a table that declares nothing of it.

    A published total that counts core contributions counts none for a country or region among
    `recipients`, so a definition that names one has no scope of its own to state."""
    if provenance is not None and provenance in _COMPOSITE_SCOPES:
        return _COMPOSITE_SCOPES[provenance]
    if (dataset, measure) in _BILATERAL_ROWS:
        return "bilateral"
    if any(recipient != DAC_ALL_RECIPIENTS for recipient in recipients):
        return None
    return next(
        (
            row.scope
            for row in PUBLISHED_PROVIDER_SCOPES
            if row.dataset == dataset and codes.get(row.code_system) == row.code
        ),
        None,
    )
