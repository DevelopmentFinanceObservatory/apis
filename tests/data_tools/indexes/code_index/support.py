import gzip
import json
from collections.abc import Sequence
from pathlib import Path

from dfo_data_tools.indexes.code_index.exchange.export_codes import ExportReader
from dfo_data_tools.indexes.code_index.exchange.loader import parse_index, parse_measure_axes
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import ImpliedValue, MeasureIndex

INDEX_FIXTURE = Path(__file__).parents[3] / "fixtures" / "code_index" / "index.json.gz"
PRODUCTION_CODES = Path(__file__).parents[3] / "fixtures" / "code_index" / "production_codes.json"
"""Code dcids of production's published index, a graph with no IATI import."""

_GZIP_MAGIC = b"\x1f\x8b"


def load_index(source: Path | str) -> CodeIndex:
    return parse_index(_read_document(source), source=source)


def load_measure_axes(source: Path | str) -> MeasureIndex:
    return parse_measure_axes(_read_document(source), source=source)


def _read_document(source: Path | str) -> dict:
    """Decompresses on the gzip magic number."""
    raw = Path(source).read_bytes()
    if raw[:2] == _GZIP_MAGIC:
        raw = gzip.decompress(raw)
    return json.loads(raw)


def unstated_implied_values(
    reader: ExportReader, implied_values: Sequence[ImpliedValue]
) -> list[ImpliedValue]:
    """A value no StatVar of the measure states is no reading of it. The loader cannot check
    catalogue families, which have no index row.
    """
    return [
        declared
        for declared in implied_values
        if not reader.node_subjects(
            declared.value_dcid,
            property=declared.property_dcid,
            filters={
                "populationType": declared.population_type,
                "measuredProperty": declared.measured_property,
            },
            max_results=1,
        ).dcids
    ]
