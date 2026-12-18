"""Public link destinations shared by bundle and citation renderers."""

from urllib.parse import quote


def source_documentation_path(ref: str, *, v2: bool) -> str:
    """The documentation read for one dataset or provenance reference."""
    if v2:
        return f"/v2/graph/node/detail?id={quote(ref, safe='')}"
    return f"/api/graph/documentation/{ref}"
