"""Code index fixtures for rendering grouped Dataset roots."""

from dataclasses import replace

from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from tests.apis.datasets._groupby_doubles import _code_index


def _hierarchical_code_index() -> CodeIndex:
    """`_code_index` with `testAxis` declared a level axis. Both codes are roots, so level 0
    keeps them apart."""
    base = _code_index()
    return CodeIndex(
        stamp=base.stamp,
        declarations=tuple(
            replace(declaration, hierarchical=True, disjoint_from_children=True)
            for declaration in base.declarations.values()
        ),
        codes=base.codes,
        statvars=base.statvars,
    )
