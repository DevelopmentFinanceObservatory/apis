"""Public link destinations shared by bundle and citation renderers."""

from urllib.parse import quote


def source_documentation_path(ref: str) -> str:
    """The documentation read for one dataset or provenance reference."""
    return f"/v2/graph/node/detail?id={quote(ref, safe='')}"
