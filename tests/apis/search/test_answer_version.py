"""Keep durable rows compatible across rolling deploys."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
from pydantic import TypeAdapter

from dfo_apis.search.binding import bind, stated_words_read
from dfo_apis.search.binding.binders.gemini import decision as gemini_decision
from dfo_apis.search.binding.binders.jev import menu as jev_menu
from dfo_apis.search.binding.binders.jev import request as jev_request
from dfo_apis.search.models.doors.response import RESOLVE_RESPONSE_ADAPTER
from dfo_apis.search.runtime.clients import parser_contract, parser_fallback
from scripts.check_answer_version import check_version
from search.engine import memo_keys
from search.engine.events import Event

_ROOT = Path(__file__).parents[3]


def _prompt_builders(module: ModuleType, *functions: str) -> str:
    """Include the dynamic prompts and their constants without formatting or comments."""
    tree = ast.parse(inspect.getsource(module))
    nodes: list[ast.stmt] = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign | ast.AnnAssign)
        or (isinstance(node, ast.FunctionDef) and (not functions or node.name in functions))
    ]
    for node in nodes:
        if isinstance(node, ast.FunctionDef) and ast.get_docstring(node) is not None:
            node.body.pop(0)
    return ast.dump(ast.Module(body=nodes, type_ignores=[]))


def _fingerprint() -> str:
    contract = {
        "read": parser_fallback.FALLBACK_DIGEST,
        "bind": _prompt_builders(
            bind,
            "_build_universal_bind_prompt",
            "_listed_slots",
            "_qualifier_menu",
            "_display_taxonomy_values",
            "stated_reading",
            "_qualifier_row",
            "_candidate_row",
            "_frame_lines",
            "_window_text",
            "_taxonomy_labels_line",
            "_inserted",
        ),
        "stated_words": _prompt_builders(stated_words_read),
        "jev": _prompt_builders(jev_request),
        "menu": _prompt_builders(jev_menu),
        "decision": _prompt_builders(gemini_decision, "decision_body"),
        "schemas": [
            model.model_json_schema()
            for model in (
                bind.bind_schema(0),
                bind.bind_schema(1),
                parser_contract.Target,
                stated_words_read.StatedWordsOutput,
            )
        ],
        "response": RESOLVE_RESPONSE_ADAPTER.json_schema(mode="serialization"),
        "events": TypeAdapter(Event).json_schema(mode="serialization"),
    }
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()


def test_answer_version_covers_prompts_and_output_schemas() -> None:
    """The fingerprint comes from a process of its own, because building an OpenAPI document
    adds field descriptions to the JSON schemas pydantic gives for the answer's models."""
    printed = subprocess.run(
        [sys.executable, "-c", f"from {__name__} import _fingerprint; print(_fingerprint())"],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert printed.returncode == 0, printed.stderr
    assert printed.stdout.strip() == memo_keys.ANSWER_CONTRACT_SHA256, (
        "Bump ANSWER_VERSION and record the changed ANSWER_CONTRACT_SHA256."
    )


def test_overwriting_a_contract_or_reusing_an_old_version_fails() -> None:
    base = 'ANSWER_VERSION = 3\nANSWER_CONTRACT_SHA256 = "before"'
    changed = base.replace("before", "after")
    with pytest.raises(SystemExit, match="Increase"):
        check_version(base, changed)
    with pytest.raises(SystemExit, match="Increase"):
        check_version(base, base.replace("3", "2"))
    check_version(base, base)
    check_version(base, changed.replace("3", "4"))
