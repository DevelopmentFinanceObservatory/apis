"""Every use of a takedown, a withdrawal, or a deleted account is known to the rollback check: by a
migration that shipped with it, or by a `HONOURS` line.

The test compares, for each module, the names it uses that read a marker. It misses a second use
of a name inside a module that has it, and any change inside the stores or the maintenance tasks
(`_WRITERS`)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from dfo_apis.presentation.store import migrate as presentation_migrate
from dfo_apis.stores.database import migrate

_SRC = Path(migrate.__file__).parents[2]

_MARKERS = re.compile(
    r"\b(datasets\.(withdrawal|version_revocation)"
    r"|presentation\.(component_withdrawal|component_subject))\b"
)
"""The tables whose rows say that something was taken down, withdrawn, or deleted."""

_SHARED = "presentation/reads/withdrawn.py"
"""Reads markers for the doors, so a door that uses it reads one too."""

_WRITERS = ("maintenance/", "stores/", "datasets/versions/storage/", "presentation/store/")
"""Operator tasks and the stores themselves. What reads through a store is what honours."""

_STORES = _WRITERS[1:]

_QUERY = "a query"
"""Stands for a marker table named in a module's own query."""

_COMMON = {"lift", "register", "write"}
"""Store functions that read a marker and share their name with unrelated ones."""

_BY_MIGRATION = {
    "datasets/analysis/builds/build.py": {"has_version"},
    "datasets/analysis/builds/version_descriptions.py": {"get_descriptions", "withdrawals_of"},
    "datasets/execution/verify.py": {"get_withdrawal", "withdrawals_of"},
    "datasets/analysis/roots/recorded.py": {"read_version_state"},
    "datasets/doors/minting/heads.py": {"read_stored_heads"},
    "datasets/doors/stored/description.py": {"get_withdrawal"},
    "datasets/doors/stored/versions.py": {"read_version_state"},
    "datasets/execution/v2_jobs.py": {"get_withdrawal", "has_version"},
    "datasets/render/retention.py": {"read_version_state"},
    "datasets/serving/builds/admission.py": {
        "get_withdrawal",
        "readable_replacement",
        "uncut_withdrawal",
        "withdrawals_of",
    },
    "datasets/serving/builds/component_retention.py": {
        "end_keeps",
        "get_withdrawal",
        "saved_frames",
        "withdrawals_of",
    },
    "datasets/serving/builds/expiry.py": {"lock_version"},
    "datasets/serving/builds/frame_record.py": {"get_withdrawal"},
    "datasets/serving/builds/keeping.py": {
        "end_keep",
        "lock_version",
        "revoke_pinned_pairs",
        "unkept_versions",
        "withdrawals_of",
    },
    "datasets/serving/builds/publication.py": {
        "get_withdrawal",
        "lock_version",
        "withdrawals_of",
    },
    "datasets/serving/builds/refused_reads.py": {"get_withdrawal"},
    "datasets/serving/builds/share_holds.py": {"end_keeps"},
    "datasets/serving/builds/staleness.py": {"get_withdrawal"},
    "datasets/serving/builds/takedown.py": {
        "api_versions",
        "closed_with",
        "get_withdrawal",
        "insert_purge",
        "insert_withdrawal",
        "revoked_unwithdrawn",
        "set_blocks",
        "takedown_ids",
        "takedown_reason",
        "unpurged",
        "withdrawals_of",
    },
    "datasets/serving/heads/render_ahead.py": {_QUERY},
    "datasets/serving/operations/amounts_check.py": {"lock_version"},
    "datasets/serving/operations/jobs.py": {"withdrawn_condition"},
    "datasets/serving/reads/persisted_responses.py": {"read_version_state"},
    "datasets/serving/reads/stored_reads.py": {"read_version_state"},
    "presentation/components/accounts.py": {"a query", "fence_subject", "withdrawals_of"},
    "presentation/components/component_pass.py": {"get_withdrawal"},
    "presentation/components/mapping.py": {
        "a query",
        "record_legacy_snapshot_slots",
        "retained_page_versions",
        "saved_frames",
    },
    "presentation/components/withdraw.py": {"a query", "record_withdrawal", "release_withdrawal"},
    "presentation/components/write.py": {
        "a query",
        "lock_subjects",
        "record_withdrawal",
        "release_withdrawal",
        "withdrawn_live_item",
        "subject_active",
    },
    "presentation/reads/retention.py": {"get_withdrawal"},
    "presentation/doors/shares.py": {"delete_share"},
    "presentation/shares/operations.py": {"delete_share", "snapshot_share"},
    "presentation/shares/search_parts.py": {"get_withdrawal"},
    "presentation/shares/slot_pass.py": {"withdrawals_of"},
    "v2/builds.py": {"get_withdrawal"},
    "v2/citation_links.py": {"get_withdrawal"},
    "v2/component_edits.py": {"saved_frames"},
    "v2/component_page.py": {"historical_page_drawings"},
    "v2/component_render.py": {"withdrawals_of"},
    "v2/component_compatibility.py": {"saved_frames"},
    "v2/components.py": {"saved_frames", "withdrawals_of", "withdrawn_among"},
    "v2/datasets.py": {"get_withdrawal", "list_versions", "saved_frames", "resolve_saved_frame"},
    "v2/derive.py": {"get_withdrawal"},
    "v2/mount.py": {"saved_frames"},
    "v2/jobs.py": {"get_withdrawal"},
    "v2/stored_shares.py": {"delete_share"},
    "v2/stored_files.py": {"read_saved_file", "saved_frames"},
    "v2/versions.py": {
        "get_withdrawal",
        "readable_replacement",
        "readable_replacements",
        "withdrawals_of",
    },
}
"""The names that read a marker, by the module that uses them, which the check knows by the
marker's migration (`V2_STATE`). Add one only when it ships with the migration that creates what it
reads, or when it guards a write of its own module alone, which an image without the module does not
make (`amounts_check.py`), or when an operator's command only prints it (`takedown_reason`), or
when it decides only whether a new version may be built
(`has_version`, `refused_reads.py`), whose rows the reads of its build and its publication check, or
when an image without the read makes the same one in another module (`admission.py`,
`staleness.py`, and `keeping.py`, in `publication.py` and `v2/versions.py`, `component_page.py`, in
`components.py`, and `component_edits.py`, in `component_writes.py`). Any other new read of an older marker goes in
`_BY_STATEMENT`, since an image can hold the migration and lack the read."""

_BY_STATEMENT = {
    "dataset_blocks_in_api": {
        "datasets/analysis/published.py": {"record_version"},
        "datasets/doors/stored/observations.py": {"record_version"},
        "datasets/runtime/delivery.py": {"record_version"},
        "datasets/serving/builds/takedown.py": {"v2_pairs"},
        "datasets/serving/reads/serve.py": {"record_version"},
        "datasets/versions/manifests/manifest.py": {"record_version"},
    },
    "withdrawn_contents_in_every_unit": {
        "datasets/serving/builds/takedown.py": {"read_withdrawn_datasets"},
    },
    "withdrawn_rows_in_api": {
        "datasets/serving/builds/build.py": {"uncut_withdrawal"},
        "datasets/serving/builds/keeping.py": {"withdrawn_references"},
        "datasets/serving/builds/takedown.py": {
            "api_family",
            "revoke_pairs",
            "standing_versions",
        },
        "datasets/serving/reads/serve.py": {"write_version"},
    },
    "withdrawn_inputs_at_computed_addresses": {
        "datasets/analysis/published.py": {"read_version_state"},
        "datasets/doors/computed/export_files.py": {"read_version_state"},
    },
    "withdrawn_versions_in_components": {
        "presentation/reads/withdrawn.py": {"withdrawn_frame"},
    },
    "closed_accounts_in_components": {
        "v2/component_compatibility.py": {"withdrawn_or_closed"},
        "v2/components.py": {"hidden_legacy_share", "list_components", "sample_components"},
    },
    "withdrawn_components_and_inputs_in_shares": {
        "presentation/reads/withdrawn.py": {"withdrawn_references"},
        "presentation/shares/operations.py": {"removed_components"},
        "presentation/shares/visible.py": {"removed_components", "slot_cards"},
        "presentation/shares/mapped_titles.py": {
            "closed_cards",
            "removed_by_operator",
            "slot_cards",
            "withdrawn_among",
        },
        "presentation/shares/withdrawn_cards.py": {"slot_cards"},
    },
    "withdrawn_versions_in_shares": {
        "presentation/components/mapping.py": {"withdrawn_references"},
        "presentation/shares/operations.py": {"withdrawn_among"},
        "presentation/shares/slots.py": {"slot_withdrawals"},
    },
}
"""The same for each protection a `HONOURS` line states. An image states it only when it has every
one of these."""

_CONTAINED = {"withdrawn_contents": "withdrawn_contents_in_every_unit"}
"""A stated protection that no check asks for, by the stronger one that a check does. Its line stays,
since a forward deploy is refused when the target drops a protection the serving image states."""


def _strings(node: ast.AST) -> list[str]:
    """The string literals under `node` but for docstrings and other bare strings."""
    bare = {id(each.value) for each in ast.walk(node) if isinstance(each, ast.Expr)}
    return [
        each.value
        for each in ast.walk(node)
        if isinstance(each, ast.Constant) and isinstance(each.value, str) and id(each) not in bare
    ]


def _used(tree: ast.AST) -> set[str]:
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} | {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }


def _called(call: ast.Call) -> str | None:
    """The function of its own module, or the method of its own object, that `call` calls."""
    match call.func:
        case ast.Name(id=name) | ast.Attribute(value=ast.Name(id="self"), attr=name):
            return name
    return None


def _marker_readers(trees: dict[str, ast.Module]) -> dict[str, set[str]]:
    """The modules outside `_WRITERS` that read a marker, each with the names it does so by: a
    public function that names a marker table in a query, a store's public function that uses one
    of those, a wrapper in the same store module, and `_QUERY`."""
    functions = [
        (path, node)
        for path, tree in trees.items()
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    ]
    direct = {
        node.name for _, node in functions if any(_MARKERS.search(text) for text in _strings(node))
    }
    helpers = {
        node.name
        for path, node in functions
        if path.startswith((*_STORES, _SHARED)) and _used(node) & (direct - _COMMON)
    }
    local_helpers = {
        (path, node.name) for path, node in functions if node.name in helpers - _COMMON
    }
    wrappers = {
        node.name
        for path, node in functions
        if path.startswith(_STORES)
        and isinstance(last := node.body[-1], ast.Return)
        and isinstance(last.value, ast.Call)
        and (path, _called(last.value)) in local_helpers
    }
    named = {name for name in direct | helpers | wrappers if not name.startswith("_")} - _COMMON
    found = {
        path: (_used(tree) & named)
        | ({_QUERY} if any(_MARKERS.search(text) for text in _strings(tree)) else set())
        for path, tree in trees.items()
        if not path.startswith(_WRITERS)
    }
    return {path: names for path, names in found.items() if names}


def _stated(tree: ast.Module) -> set[str]:
    return {
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "HONOURS" for target in node.targets)
    }


def test_every_read_of_a_marker_is_known_to_the_rollback_check():
    trees = {
        path.relative_to(_SRC).as_posix(): ast.parse(path.read_text())
        for path in _SRC.rglob("*.py")
    }
    stating = {path: names for path, tree in trees.items() if (names := _stated(tree))}

    assert "withdrawn_versions_in_shares" in stating["presentation/shares/visible.py"]

    # The check's own queries name every table, so they prove no reader of one.
    del trees["stores/database/migrate.py"]
    named = {
        found[0]
        for tree in trees.values()
        for text in _strings(tree)
        for found in _MARKERS.findall(text)
    }
    assert len(named) == 4
    expected = {path: set(names) for path, names in _BY_MIGRATION.items()}
    for modules in _BY_STATEMENT.values():
        for path, names in modules.items():
            expected.setdefault(path, set()).update(names)
    assert _marker_readers(trees) == expected

    triggers = {check.trigger for checks in migrate.V2_STATE.values() for check in checks}
    files = {
        *migrate.migration_manifest(),
        *migrate.migration_manifest(presentation_migrate.MIGRATIONS_DIR),
    }
    stated = set().union(*stating.values())
    assert stated - _CONTAINED.keys() == triggers - files == _BY_STATEMENT.keys()
    assert _CONTAINED.keys() <= stated
    assert {*_CONTAINED.values()} <= triggers
