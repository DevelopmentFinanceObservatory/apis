from __future__ import annotations

import ast
from pathlib import Path

_SRC = Path(__file__).parents[4] / "src"
# An entry follows its package when it moves from src/search to src/dfo_apis/search.
_READER_DIRS = (
    _SRC / "search" / "engine" / "region",
    _SRC / "dfo_apis" / "search" / "binding" / "binders",
)
_RAW_TEXT_ATTRIBUTES = ("query_text", "role_query", "bind_query")

# Why the response cache covers each read of the request's text, by (module, function, expression),
# with the read count:
# - "whole text": the layer-2 key includes `query_text` whole (`parsed_key`).
# - "role signal": the key includes the posted parts and `raw_query` the role query is built from.
# - "jev": only Jev reads the field, and a binder that reads the query's text looks up nothing on
#   layer 2.
# - "bind query": built from the same posted parts; the key tracks its text
#   (`CacheScope._keyed_texts`).
# - "words read": the text is noted (`note_words_read`), so layer 2 stores nothing its key lacks.
# - "request": builds a binder request, whose readers are listed here.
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
    found = _raw_text_reads()

    assert found == {key: count for key, (count, _reason) in _COVERED.items()}
