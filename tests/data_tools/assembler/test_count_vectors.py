"""The chart count vectors committed in `tests/fixtures/chart_count_vectors.json` are the ones
dfo-apis' own resolver and limit checks give today."""

from __future__ import annotations

from dfo_data_tools.assembler.catalogue import CatalogueRelease
from tests.data_tools.assembler.count_vectors import (
    REGENERATE_COMMAND,
    VECTORS_PATH,
    build_vectors,
    render_vectors,
)


def test_the_chart_count_vectors_are_current(release: CatalogueRelease):
    regenerated = render_vectors(build_vectors(release=release))

    assert VECTORS_PATH.is_file(), f"no vectors file; write it with `{REGENERATE_COMMAND}`"
    # The text, not the parsed JSON, so a change of layout or key order fails too.
    assert VECTORS_PATH.read_text(encoding="utf-8") == regenerated, (
        "the chart count vectors differ from what dfo-apis' resolver gives; "
        f"regenerate them with `{REGENERATE_COMMAND}` and commit the file"
    )
