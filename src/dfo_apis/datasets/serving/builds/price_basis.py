"""The price basis of a stored version's native currency units, read from the facts stored with
the version, so every reader that names its units gives them the words its build gave."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import cast

from dfo_apis.datasets.identities.adapter import shape_measurement_qualifier
from dfo_apis.datasets.render.bundle import native_price_basis
from dfo_apis.datasets.serving.reads.persisted_responses import refs_from_resolved_stat_vars
from dfo_apis.stores.database.v2_versions import Version
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.output.projection import PriceBasis


def version_price_basis(
    version: Version | None, code_index: CodeIndex | None
) -> Callable[[object], PriceBasis | None]:
    """The price basis a build of `version` gives its native units (`native_price_basis`), read
    from the manifest facts stored with it. A derived version's build gives none, and neither
    does a row with no manifest or rows of no version (`None`)."""
    if version is None or version.inputs or version.manifest is None:
        return lambda _stat_var: None
    definition = cast("Mapping[str, object]", version.manifest.get("definition") or {})
    trace = cast("Mapping[str, object]", version.manifest.get("trace") or {})
    return native_price_basis(
        code_index,
        resolved_stat_var_refs=refs_from_resolved_stat_vars(
            cast("list[Mapping[str, object]]", trace.get("resolved_stat_vars") or [])
        ),
        shape_qualifier=shape_measurement_qualifier(
            cast("Mapping[str, object]", definition.get("identity") or {})
        ),
    )


def stated_prices(version: Version, code_index: CodeIndex | None) -> frozenset[PriceBasis | None]:
    """The prices that the native currency units of a base `version` are at: one for each of its
    statistical variables, or for all of them where its manifest records none. A variable that
    states none is at current prices, as a conversion takes it (`candidates.nominal_currency`).
    `None` where the version has no manifest, so its prices are not known."""
    if version.manifest is None:
        return frozenset({None})
    trace = cast("Mapping[str, object]", version.manifest.get("trace") or {})
    refs = refs_from_resolved_stat_vars(
        cast("list[Mapping[str, object]]", trace.get("resolved_stat_vars") or [])
    )
    stated = version_price_basis(version, code_index)
    return frozenset(stated(ref) or "current" for ref in refs or [None])


__all__ = ["stated_prices", "version_price_basis"]
