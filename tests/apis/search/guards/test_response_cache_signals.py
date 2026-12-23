"""Guards against adding a read of the request's text the response cache does not cover."""

from __future__ import annotations

import ast
from pathlib import Path

_SRC = Path(__file__).parents[4] / "src"
# The region and binder packages, in whichever of src/search and src/dfo_apis/search each now
# sits; an entry follows its package when the package moves.
_READER_DIRS = (
    _SRC / "search" / "engine" / "region",
    _SRC / "dfo_apis" / "search" / "binding" / "binders",
)
_RAW_TEXT_ATTRIBUTES = ("query_text", "role_query", "bind_query")

# How the response cache covers each read of the request's own text in the region and
# binder packages, by (module, function, expression): the read count and the reason.
# - "whole text": a single-part read query's `ResolveState.query_text`, which the layer-2
#   key holds whole as the reading's `ParsedInput.raw_query` (`parsed_key`).
# - "role signal": the role query, which the layer-2 key holds as the posted parts and
#   `raw_query` it is built from.
# - "jev": a request field only Jev reads, and a binder that reads the query's text looks
#   up nothing on layer 2 (`Binder.reads_query_text`).
# - "bind query": the role query with the words for the sides a part opens, built from the same
#   posted parts, whose text the key tracks beside it (`CacheScope._keyed_texts`).
# - "words read": the house move's and the currency questions, which note the text they read
#   (`degraded_reads.note_words_read`), so layer 2 stores none of the answer where its key
#   lacks that text (`CacheScope._unkeyed_words`).
# - "request": building a binder request (`BindRequest.query_text`), each of whose readers
#   is listed here.
_COVERED = {
    ("request.py", "bind_request", "request.query_text"): (3, "jev"),
    ("phase_election.py", "_part_basis", "state.query_text"): (1, "whole text"),
    ("phase_election.py", "_default_disclosures", "state.query_text"): (1, "whole text"),
    ("phase_election.py", "_query_rule_facts", "state.query_text"): (1, "whole text"),
    ("phase_election.py", "_settle_role_bindings", "state.query_text"): (1, "whole text"),
    ("phase_election.py", "query_rule_bindings", "facts.query_text"): (1, "whole text"),
    ("phase_intake.py", "_currency_text", "state.query_text"): (3, "words read"),
    ("phase_rank_bind.py", "_completed_frame", "state.query_text"): (1, "whole text"),
    ("phase_rank_bind.py", "_house_dataset_step", "request.query_text"): (1, "words read"),
    ("phase_rank_bind.py", "_phase_bind", "state.query_text"): (2, "whole text"),
    ("phase_rank_bind.py", "_phase_bind", "state.bind_query"): (1, "bind query"),
    ("phase_rank_bind.py", "_phase_bind", "state.role_query"): (1, "request"),
    ("phase_rank_bind.py", "_phase_prune_and_rank", "state.query_text"): (1, "whole text"),
    ("phase_rank_bind.py", "_query_records", "state.query_text"): (1, "whole text"),
    ("pipeline.py", "_run_phases", "state.role_query"): (1, "role signal"),
    ("place_roles.py", "_contradicted_names", "state.role_query"): (1, "role signal"),
    ("value_labels.py", "_worded_values", "state.query_text"): (1, "whole text"),
}


def _raw_text_reads() -> dict[tuple[str, str | None, str], int]:
    """Each loaded `<name>.query_text` and `<name>.role_query` reference in the region and
    binder packages, counted by module, enclosing function and expression."""
    reads: dict[tuple[str, str | None, str], int] = {}

    def walk(node: ast.AST, path: Path, function: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            inner = (
                child.name
                if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef)
                else function
            )
            if (
                isinstance(child, ast.Attribute)
                and isinstance(child.ctx, ast.Load)
                and isinstance(child.value, ast.Name)
                and child.attr in _RAW_TEXT_ATTRIBUTES
            ):
                key = (path.name, function, f"{child.value.id}.{child.attr}")
                reads[key] = reads.get(key, 0) + 1
            walk(child, path, inner)

    for directory in _READER_DIRS:
        for path in sorted(directory.rglob("*.py")):
            walk(ast.parse(path.read_text(), filename=str(path)), path, None)
    return reads


def test_every_read_of_the_request_s_text_is_covered_by_the_response_cache() -> None:
    """Every read of the request's own text in the region and binder packages is one the
    response cache covers (`_COVERED`): the layer-2 key holds the text or a signal computed
    from it, the binder that reads it looks up nothing on layer 2, or the read is noted so
    layer 2 stores nothing of the request. A read added anywhere else, or a reader moved,
    fails here until it is covered and listed."""
    found = _raw_text_reads()

    assert found == {key: count for key, (count, _reason) in _COVERED.items()}
