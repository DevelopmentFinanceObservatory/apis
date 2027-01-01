"""`migrate verify-compatible` against a head-migrated Postgres clone, with the other image the
last pre-v2 image, whose manifests `compatibility/pre_v2_*.json` hold: they were built with
`git ls-tree` and `git cat-file blob` over that commit's two migration directories."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Collection
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path

import pytest

from dfo_apis.datasets.serving.operations.jobs import LiveJobStore
from dfo_apis.presentation.store import migrate as presentation_migrate
from dfo_apis.stores.database import migrate
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.migrate import (
    _BOOKKEEPING_TABLE,
    _PRESENTATION_TABLE,
    NEVER_OVERRIDE,
    OVERRIDABLE,
    apply_pending,
    read_manifest,
    run_compatibility_check,
    verify_compatible,
)
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore, Transaction
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    live_database,  # noqa: F401 (fixture)
    live_params,
)
from tests.apis.v2.support import facts_of

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_MANIFESTS = Path(__file__).parent / "compatibility"
_PRE_V2 = {
    _BOOKKEEPING_TABLE: _MANIFESTS / "pre_v2_datasets.json",
    _PRESENTATION_TABLE: _MANIFESTS / "pre_v2_presentation.json",
}
_DIRS = {
    _BOOKKEEPING_TABLE: migrate.MIGRATIONS_DIR,
    _PRESENTATION_TABLE: presentation_migrate.MIGRATIONS_DIR,
}
_T0 = datetime(2026, 12, 1, tzinfo=UTC)
_DATASET = "spec_" + "d" * 32
_COMPONENT = "comp_" + "0" * 26


@pytest.fixture
def store() -> LiveDatasetStore:
    """The clone with the Presentation store's migrations applied beside the Datasets ones."""
    apply_pending(
        connect=connect_live,
        migrations_dir=presentation_migrate.MIGRATIONS_DIR,
        substitutions={
            "RUNTIME_DB_USER": os.environ.get(
                "DATASET_STORE_RUNTIME_DB_USER", "runtime-placeholder@ci.dev"
            )
        },
        bookkeeping_schema="presentation",
        bookkeeping_table=_PRESENTATION_TABLE,
    )
    pool = ConnectionPool(connect=connect_live, size=1)
    yield LiveDatasetStore(connections=pool)
    pool.close_all()


def _codes(table: str) -> list[str]:
    other = read_manifest(_PRE_V2[table].read_text(), bookkeeping_table=table).migrations
    refusals = verify_compatible(
        connect=connect_live, other=other, migrations_dir=_DIRS[table], bookkeeping_table=table
    )
    return [refusal.code for refusal in refusals]


@pytest.mark.parametrize("table", [_BOOKKEEPING_TABLE, _PRESENTATION_TABLE])
def test_the_pre_v2_image_runs_beside_a_head_store_with_no_v2_state(store, table, capsys):
    ran = run_compatibility_check(
        other_manifest=_PRE_V2[table],
        connect=connect_live,
        migrations_dir=_DIRS[table],
        bookkeeping_table=table,
    )

    assert ran == 0, capsys.readouterr().out
    outcome = json.loads(capsys.readouterr().out)
    assert outcome["compatible"] is True
    triggers = {check.trigger for check in migrate.V2_STATE[table]}
    assert triggers <= {*outcome["lacked"], *outcome["unstated"]}


def _v2_job(store: LiveDatasetStore) -> None:
    jobs = LiveJobStore(store=store, now=lambda: _T0, backlog_max=20, deadline_seconds=3_600)
    jobs.create_or_join(
        kind="build",
        dataset=_DATASET,
        mode="latest",
        build_rule="r1",
        estimate=Estimate(rows=1, requests=1),
        inline=False,
    )


def _v2_definition(tx: Transaction) -> None:
    """A definition as `registry._register_in` writes an identity version 2 one, with no
    version built."""
    tx.execute(
        "INSERT INTO datasets.spec_registry (spec_id, identity_version, identity_bytes, "
        "identity_digest) VALUES (%s, '2', %s, '')",
        (_DATASET, b'{"identity_version":2}'),
    )
    tx.execute(
        "INSERT INTO datasets.spec_definition (spec_id, schema_version, definition) "
        "VALUES (%s, 1, %s)",
        (_DATASET, json.dumps({"schema_version": 1, "spec_id": _DATASET, "identity": {}})),
    )
    v2.insert_dataset(tx, dataset_id=_DATASET, identity_version="2")


def _v2_version(tx: Transaction) -> None:
    _v2_definition(tx)
    v2.insert_version(
        tx,
        v2.Version(
            version_id="cv_" + "1" * 32,
            dataset_id=_DATASET,
            built_at=_T0,
            read_at=_T0,
            release="rel-20261201-001",
            release_read_at=_T0,
            facts=facts_of(rows_sha256="5e0d"),
            files={"csv": v2.RecordedFile(object_name="working/1.csv", bytes=1, sha256="ab")},
            expires_at=_T0 + timedelta(days=30),
        ),
    )


def _account_pin(tx: Transaction) -> None:
    # The pin's inventory and version rows play no part in the check, so the clone drops the
    # foreign keys that would ask for them.
    for row in tx.fetch_all(
        "SELECT conname FROM pg_constraint "
        "WHERE conrelid = 'datasets.artifact_reference'::regclass AND contype = 'f'"
    ):
        tx.execute(f'ALTER TABLE datasets.artifact_reference DROP CONSTRAINT "{row["conname"]}"')
    tx.execute(
        "INSERT INTO datasets.artifact_reference (principal, artifact_digest, subject_id, "
        "content_version, reference_kind, created_at) VALUES (%s, 'sha256:ab', %s, %s, 'pin', %s)",
        ("account:svc@proj.iam.gserviceaccount.com", "spec_x", "cv_" + "2" * 32, _T0),
    )


def _v2_component(tx: Transaction) -> None:
    tx.execute(
        "INSERT INTO presentation.v2_component (id, kind, published, current_revision, state_seq) "
        "VALUES (%s, 'chart', true, 1, 1)",
        (_COMPONENT,),
    )
    tx.execute(
        "INSERT INTO presentation.v2_component_revision (component_id, revision, editing_state) "
        "VALUES (%s, 1, '{}'::jsonb)",
        (_COMPONENT,),
    )


def _answer_share(tx: Transaction) -> None:
    """A live share of a v2 answer whose dataset has no version, as `search_parts.answer_payload`
    writes it: no `v2_version` row exists."""
    payload = {
        "identity_version": 2,
        "query": "aid to Kenya",
        "parts": [],
        "version_parts": [
            {
                "part_index": 0,
                "spec_id": _DATASET,
                "identity": {},
                "entity_groups": None,
                "variable_text": "aid to Kenya",
                "operations": [],
                "assumptions": None,
                "entry": None,
                "content_version": None,
                "artifact_digest": None,
            }
        ],
    }
    tx.execute(
        "INSERT INTO presentation.share (id, kind, mode, title, payload) "
        "VALUES ('Ab3dEf7h', 'search', 'live', 'aid to Kenya', %s)",
        (json.dumps(payload),),
    )


def _component_write(tx: Transaction) -> None:
    tx.execute(
        "INSERT INTO presentation.component_write (intent_key, actor_key, batch_id, ordinal, "
        "attempt, component_id, base_seq, request, state, lease_until, result_revision) VALUES "
        "(%s, 'user:a', gen_random_uuid(), 0, 1, %s, 0, '{}'::jsonb, 'settled', now(), 1)",
        ("a" * 64, _COMPONENT),
    )


def _component_subject(tx: Transaction) -> None:
    tx.execute(
        "INSERT INTO presentation.component_subject (owner_kind, owner) VALUES ('user', 'a')"
    )


def _in_tx(seed: Callable[[Transaction], None]) -> Callable[[LiveDatasetStore], None]:
    def run(store: LiveDatasetStore) -> None:
        with store.transaction() as tx:
            seed(tx)

    return run


@pytest.mark.parametrize(
    ("table", "seed", "code"),
    [
        (_BOOKKEEPING_TABLE, _v2_job, "v2_jobs_present"),
        (_BOOKKEEPING_TABLE, _in_tx(_v2_version), "v2_versions_present"),
        (_BOOKKEEPING_TABLE, _in_tx(_v2_definition), "v2_definitions_present"),
        (_BOOKKEEPING_TABLE, _in_tx(_account_pin), "account_pin_principals"),
        (_PRESENTATION_TABLE, _in_tx(_v2_component), "v2_components_present"),
        (_PRESENTATION_TABLE, _in_tx(_answer_share), "answer_shares_present"),
        (_PRESENTATION_TABLE, _in_tx(_component_write), "component_writes_present"),
        (_PRESENTATION_TABLE, _in_tx(_component_subject), "component_subjects_present"),
    ],
    ids=lambda value: value if isinstance(value, str) and "_" in value else None,
)
def test_v2_state_refuses_the_pre_v2_image_by_its_kind(store, table, seed, code, capsys):
    seed(store)

    assert code in _codes(table)
    ran = run_compatibility_check(
        other_manifest=_PRE_V2[table],
        connect=connect_live,
        migrations_dir=_DIRS[table],
        bookkeeping_table=table,
    )
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert ran in NEVER_OVERRIDE.values()
    assert code in {line["refused"] for line in lines}


def test_a_v2_aware_image_is_not_refused_for_v2_state(store):
    """The state check guards an image without the v2 marker migration alone."""
    _v2_job(store)
    with store.transaction() as tx:
        _v2_version(tx)
    other = migrate.migration_manifest(migrate.MIGRATIONS_DIR)

    refusals = verify_compatible(connect=connect_live, other=other)

    assert refusals == []


def test_a_migration_the_store_never_applied_refuses_the_other_image(store):
    other = read_manifest(
        _PRE_V2[_BOOKKEEPING_TABLE].read_text(), bookkeeping_table=_BOOKKEEPING_TABLE
    ).migrations
    other["0066_later_dev.sql"] = "0" * 64
    changed = next(iter(other))
    other[changed] = "f" * 64

    refusals = verify_compatible(connect=connect_live, other=other)

    assert {(r.code, r.subject) for r in refusals} == {
        ("migration_unrecorded", "0066_later_dev.sql"),
        ("migration_digest_differs", changed),
    }


def test_the_incoming_image_checks_the_serving_pre_v2_image_before_it_migrates(store, monkeypatch):
    """Before `up`, the incoming image's unapplied files need its approval at their digest."""
    with store.transaction() as tx:
        tx.execute(f"DELETE FROM {_BOOKKEEPING_TABLE} WHERE version >= '1000'")
    other = read_manifest(
        _PRE_V2[_BOOKKEEPING_TABLE].read_text(), bookkeeping_table=_BOOKKEEPING_TABLE
    ).migrations

    assert verify_compatible(connect=connect_live, other=other) == []

    monkeypatch.delitem(migrate._ROLLBACK_SAFE, (_BOOKKEEPING_TABLE, "1019_held_id.sql"))
    refusals = verify_compatible(connect=connect_live, other=other)
    assert [(r.code, r.subject) for r in refusals] == [("migration_unapproved", "1019_held_id.sql")]


def _lines(capsys) -> list[dict]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def test_a_forward_deploy_over_the_pre_v2_image_warns_of_v2_state_a_rollback_refuses(store, capsys):
    """The serving pre-v2 image already runs beside the v2 job; the incoming image replaces it."""
    _v2_job(store)
    run = {
        "other_manifest": _PRE_V2[_BOOKKEEPING_TABLE],
        "connect": connect_live,
        "migrations_dir": migrate.MIGRATIONS_DIR,
        "bookkeeping_table": _BOOKKEEPING_TABLE,
    }
    reasons = {("1003_v2_jobs.sql", "precondition_rows"), ("1003_v2_jobs.sql", "v2_jobs_present")}

    assert run_compatibility_check(**run, direction="forward") == 0
    forward = _lines(capsys)
    assert {(line["subject"], line["warning"]) for line in forward if "warning" in line} == reasons
    assert [line for line in forward if "refused" in line] == []
    assert forward[-1]["compatible"] is True

    assert run_compatibility_check(**run) == NEVER_OVERRIDE["v2_jobs_present"]
    rollback = _lines(capsys)
    assert {(line["subject"], line["refused"]) for line in rollback} == reasons


def _changed_digest(other: dict[str, str], _monkeypatch) -> tuple[str, str]:
    changed = next(iter(other))
    other[changed] = "f" * 64
    return "migration_digest_differs", changed


def _unapproved_pending_file(store: LiveDatasetStore):
    def fault(_other: dict[str, str], monkeypatch) -> tuple[str, str]:
        with store.transaction() as tx:
            tx.execute(f"DELETE FROM {_BOOKKEEPING_TABLE} WHERE version = '1019_held_id.sql'")
        monkeypatch.delitem(migrate._ROLLBACK_SAFE, (_BOOKKEEPING_TABLE, "1019_held_id.sql"))
        return "migration_unapproved", "1019_held_id.sql"

    return fault


def _recorded_file_the_image_lacks(store: LiveDatasetStore, *, served: bool):
    """A file an earlier deploy applied and a later commit removed: `up` refuses it, whether
    or not the serving image (`served`) still holds it."""

    def fault(other: dict[str, str], _monkeypatch) -> tuple[str, str]:
        with store.transaction() as tx:
            tx.execute(
                f"INSERT INTO {_BOOKKEEPING_TABLE} (version, content_sha256) "
                f"VALUES ('1099_gone.sql', '{'0' * 64}')"
            )
        if served:
            other["1099_gone.sql"] = "0" * 64
        return "migration_absent", "1099_gone.sql"

    return fault


@pytest.mark.parametrize("fault", ["digest", "approval", "absent", "absent-served"])
def test_a_forward_deploy_still_refuses_a_digest_or_approval_fault(store, fault, monkeypatch):
    _v2_job(store)
    other = read_manifest(
        _PRE_V2[_BOOKKEEPING_TABLE].read_text(), bookkeeping_table=_BOOKKEEPING_TABLE
    ).migrations
    make = {
        "digest": _changed_digest,
        "approval": _unapproved_pending_file(store),
        "absent": _recorded_file_the_image_lacks(store, served=False),
        "absent-served": _recorded_file_the_image_lacks(store, served=True),
    }[fault]
    expected = make(other, monkeypatch)

    refusals = verify_compatible(connect=connect_live, other=other, direction="forward")

    assert [(r.code, r.subject) for r in refusals if not r.warning] == [expected]


def test_a_withdrawal_refuses_an_image_without_the_withdrawal_table(store):
    """An image with v2 components but without `1003_component_withdrawal.sql` reads no
    withdrawal, so even a released v1 withdrawal, which its precondition allows, refuses it."""
    with store.transaction() as tx:
        _v2_component(tx)
        tx.execute(
            "INSERT INTO presentation.component_withdrawal (component_id, state_seq, cause, "
            "withdrawn_by, purge_tags, released_at) "
            "VALUES (%s, 2, 'legacy_deleted', 'v1', ARRAY[%s], now())",
            (_COMPONENT, _COMPONENT),
        )
    other = {
        name: digest
        for name, digest in migrate.migration_manifest(presentation_migrate.MIGRATIONS_DIR).items()
        if name < "1003"
    }

    refusals = verify_compatible(
        connect=connect_live,
        other=other,
        migrations_dir=presentation_migrate.MIGRATIONS_DIR,
        bookkeeping_table=_PRESENTATION_TABLE,
    )

    assert [(r.code, r.subject) for r in refusals] == [
        ("component_withdrawals_present", "1003_component_withdrawal.sql")
    ]


def _component_withdrawal(tx: Transaction, *, cause: str, mapped: bool = True) -> None:
    """A withdrawal of a component that a v1 card maps to, unless `mapped` is false. No version
    was taken down."""
    _v2_component(tx)
    if mapped:
        tx.execute(
            "INSERT INTO presentation.v2_component_map (old_id, comp_id, kind, legacy_revision) "
            "VALUES ('cmp_a', %s, 'component', 1)",
            (_COMPONENT,),
        )
    tx.execute(
        "INSERT INTO presentation.component_withdrawal (component_id, state_seq, cause, "
        "withdrawn_by, purge_tags) VALUES (%s, 2, %s, 'operator', ARRAY[%s])",
        (_COMPONENT, cause, _COMPONENT),
    )


def _closed_account(tx: Transaction, *, moved: bool) -> None:
    """A deleted account with a component left to withdraw, its own or that of a guest `moved` to
    it."""
    _v2_component(tx)
    owner = ("guest", "visitor") if moved else ("user", "account")
    tx.execute("UPDATE presentation.v2_component SET owner_kind = %s, owner = %s", owner)
    tx.execute(
        "INSERT INTO presentation.component_subject (owner_kind, owner, state) "
        "VALUES ('user', 'account', 'deleted')"
    )
    if moved:
        tx.execute(
            "INSERT INTO presentation.component_subject (owner_kind, owner, state, moved_to) "
            "VALUES ('guest', 'visitor', 'moved', 'account')"
        )


def _withdrawal(tx: Transaction) -> None:
    tx.execute(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
        "VALUES (%s, 'operator', 'wrong figures')",
        ("cv_" + "1" * 32,),
    )


def _withdrawn_head(tx: Transaction) -> None:
    """A lifted block and a withdrawn latest version, as after a lift that no build has followed."""
    _v2_version(tx)
    tx.execute(
        "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s",
        ("cv_" + "1" * 32, _DATASET),
    )
    _withdrawal(tx)
    _block(tx)
    tx.execute(
        "UPDATE datasets.dataset_block SET lifted_at = now(), lifted_by = 'ops', "
        "lift_reason = 'corrected'"
    )


def _revocation(tx: Transaction) -> None:
    pair = ("spec_x", "cv_" + "2" * 32)
    tx.execute(
        "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
        "schema_version, immutable_body, recorded_at) VALUES (%s, 'spec', %s, 1, '{}', now())",
        pair,
    )
    tx.execute(
        "INSERT INTO datasets.version_revocation (subject_id, content_version, revoked_at) "
        "VALUES (%s, %s, now())",
        pair,
    )


def _refusal_exit(codes: Collection[str]) -> int:
    """An owner's withdrawal alone leaves a refusal an operator may override."""
    if set(codes) == {"slot_withdrawals_present"}:
        return OVERRIDABLE["slot_withdrawals_present"]
    return min(NEVER_OVERRIDE[code] for code in codes if code in NEVER_OVERRIDE)


_SHARES = "withdrawn_versions_in_shares"
_CARDS = "withdrawn_versions_in_components"
_ADDRESSES = "withdrawn_inputs_at_computed_addresses"
_INPUTS = "withdrawn_components_and_inputs_in_shares"
_CLOSED = "closed_accounts_in_components"
_API = "dataset_blocks_in_api"
_ROWS = "withdrawn_rows_in_api"
_CONTENTS = "withdrawn_contents_in_every_unit"
_WITHDRAWAL_CODES = {
    "api_row_withdrawals_present": _ROWS,
    "share_withdrawals_present": _SHARES,
    "component_card_withdrawals_present": _CARDS,
    "computed_address_withdrawals_present": _ADDRESSES,
    "share_input_withdrawals_present": _INPUTS,
}


def _block(tx: Transaction) -> None:
    tx.execute(
        "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
        "VALUES ('spec_x', %s, 'version_withdrawn', 'ops')",
        ("cv_" + "3" * 32,),
    )


@pytest.mark.parametrize(
    ("table", "seed", "codes"),
    [
        (_BOOKKEEPING_TABLE, None, {}),
        (
            _BOOKKEEPING_TABLE,
            _withdrawal,
            _WITHDRAWAL_CODES,
        ),
        (
            _BOOKKEEPING_TABLE,
            _withdrawn_head,
            _WITHDRAWAL_CODES | {"withheld_contents_present": _CONTENTS},
        ),
        (
            _BOOKKEEPING_TABLE,
            _revocation,
            {
                "share_revocations_present": _SHARES,
                "component_card_revocations_present": _CARDS,
                "computed_address_revocations_present": _ADDRESSES,
                "share_input_revocations_present": _INPUTS,
            },
        ),
        (
            _BOOKKEEPING_TABLE,
            _block,
            {"dataset_blocks_in_api_present": _API, "withheld_contents_present": _CONTENTS},
        ),
        *(
            (_PRESENTATION_TABLE, partial(_component_withdrawal, cause=cause), codes)
            for cause, codes in (
                (
                    "admin:wrong figures",
                    {"slot_withdrawals_present": _SHARES, "operator_withdrawals_present": _INPUTS},
                ),
                ("owner_withdrawn", {"slot_withdrawals_present": _SHARES}),
                ("takedown:cv_1", {}),
                ("legacy_slot_empty", {}),
            )
        ),
        (
            _PRESENTATION_TABLE,
            partial(_component_withdrawal, cause="admin:wrong figures", mapped=False),
            {"operator_withdrawals_present": _INPUTS},
        ),
        *(
            (
                _PRESENTATION_TABLE,
                partial(_closed_account, moved=moved),
                {"closed_account_components_present": _CLOSED},
            )
            for moved in (False, True)
        ),
    ],
    ids=[
        "no-takedown",
        "withdrawal",
        "withdrawn-head",
        "revocation",
        "block",
        "operator",
        "owner",
        "by-takedown",
        "v1",
        "operator-unmapped",
        "closed-account",
        "guest-of-closed-account",
    ],
)
def test_a_withdrawal_or_a_block_refuses_an_image_that_does_not_state_it_honours_it(
    store, tmp_path, capsys, table, seed, codes
):
    """The images hold the same migrations, so only the statement tells them apart. `codes` maps
    each code the seed gives on the store of `table` to the protection it asks for."""
    if seed is not None:
        with store.transaction() as tx:
            seed(tx)
    silent = {
        "bookkeeping_table": table,
        "migrations": migrate.migration_manifest(_DIRS[table]),
    }

    def run(manifest: dict, direction: migrate.Direction = "rollback") -> tuple[int, list[dict]]:
        path = tmp_path / "other.json"
        path.write_text(json.dumps(manifest))
        ran = run_compatibility_check(
            other_manifest=path,
            connect=connect_live,
            migrations_dir=_DIRS[table],
            bookkeeping_table=table,
            direction=direction,
        )
        return ran, _lines(capsys)

    protections = (_ADDRESSES, _API, _CARDS, _CLOSED, _CONTENTS, _INPUTS, _ROWS, _SHARES)
    ran, lines = run(silent)
    if not codes:
        asked = {
            _BOOKKEEPING_TABLE: [_API, _INPUTS, _CONTENTS, _ADDRESSES, _ROWS, _CARDS, _SHARES],
            _PRESENTATION_TABLE: [_CLOSED, _INPUTS, _SHARES],
        }
        assert (ran, lines[0]["unstated"]) == (0, asked[table])
        return
    rows = {
        code: {
            "store": table,
            "subject": protection,
            "count": 1,
            "reason": f"the other image does not state that it honours {protection}",
        }
        for code, protection in codes.items()
    }
    assert ran == _refusal_exit(codes)
    # An image that compares contents and holds a unit to be part of one is refused as one that does not.
    units = silent | {"honours": ["withdrawn_contents"]}
    assert run(units) == (ran, lines)
    named = {line["refused"]: line.pop("datasets") for line in lines if "datasets" in line}
    held = "block" if seed is _block else "withdrawn_latest_version"
    assert {
        code: [(each["dataset"], each["withheld_by"]) for each in datasets]
        for code, datasets in named.items()
    } == (
        {"withheld_contents_present": [("spec_x" if seed is _block else _DATASET, held)]}
        if "withheld_contents_present" in codes
        else {}
    )
    assert {line.pop("refused"): line for line in lines} == rows
    assert run(silent | {"honours": [*protections]})[0] == 0
    for stated in protections:
        left = {code for code, protection in codes.items() if protection != stated}
        ran, lines = run(silent | {"honours": [stated]})
        assert ran == (_refusal_exit(left) if left else 0)
        assert {line["refused"] for line in lines if "refused" in line} == left
    ran, lines = run(silent, "forward")
    assert run(units, "forward") == (ran, lines)
    for line in lines:
        line.pop("datasets", None)
    assert (ran, {line.pop("warning"): line for line in lines if "warning" in line}) == (0, rows)


def _head_without(directory: Path, *names: str) -> dict[str, str]:
    return {
        name: digest
        for name, digest in migrate.migration_manifest(directory).items()
        if name not in names
    }


def _from(first: str) -> list[str]:
    """The head's Datasets files from `first` on: an older image lacks every file after the
    first one it lacks."""
    return [name for name in migrate.migration_manifest() if name >= first]


def test_account_pins_refuse_a_v2_image_older_than_account_labelling(store):
    """`1021_v2_live_components.sql` is the first file added after account labelling, so an
    image that has 1003 and lacks 1021, and every file after it, hashes `account:` pins."""
    with store.transaction() as tx:
        _account_pin(tx)
    other = _head_without(migrate.MIGRATIONS_DIR, *_from("1021"))

    refusals = verify_compatible(connect=connect_live, other=other)

    assert [(r.code, r.subject) for r in refusals] == [
        ("account_pin_principals", "1021_v2_live_components.sql")
    ]


@pytest.mark.parametrize("lifted", [False, True], ids=["standing", "lifted"])
def test_withheld_rows_refuse_an_image_that_compares_none(store, lifted):
    with store.transaction() as tx:
        _block(tx)
        tx.execute(
            "INSERT INTO datasets.withheld_rows (version_id, stat_var, nodes, set_by) "
            "SELECT version_id, 'SV', '{}', 'ops' FROM datasets.dataset_block"
        )
        if lifted:
            tx.execute(
                "UPDATE datasets.dataset_block SET lifted_at = now(), lifted_by = 'ops', "
                "lift_reason = 'corrected'"
            )

    refusals = verify_compatible(
        connect=connect_live,
        other=_head_without(migrate.MIGRATIONS_DIR, *_from("1040")),
        honours={_API, _CONTENTS},
    )

    subject = "1040_v2_withheld_rows.sql"
    assert [(r.code, r.subject, r.count) for r in refusals] == (
        [] if lifted else [("withheld_rows_present", subject, 1)]
    )


@pytest.mark.parametrize("lifted", [False, True], ids=["standing", "lifted"])
def test_a_standing_block_refuses_an_image_that_reads_none(store, lifted):
    """An image without 1029 would build and publish a blocked dataset."""
    with store.transaction() as tx:
        _block(tx)
        if lifted:
            tx.execute(
                "UPDATE datasets.dataset_block SET lifted_at = now(), lifted_by = 'ops', "
                "lift_reason = 'corrected'"
            )

    refusals = verify_compatible(
        connect=connect_live, other=_head_without(migrate.MIGRATIONS_DIR, *_from("1029"))
    )

    expected = (
        []
        if lifted
        else [
            ("dataset_blocks_present", "1029_v2_dataset_block.sql", 1),
            ("dataset_blocks_in_api_present", _API, 1),
            ("withheld_contents_present", _CONTENTS, 1),
        ]
    )
    assert [(r.code, r.subject, r.count) for r in refusals] == expected


def test_a_refusal_names_the_first_withheld_datasets_and_what_ends_each(store):
    """A dataset with both a block and a withdrawn latest version counts once, as blocked."""
    with store.transaction() as tx:
        _withdrawn_head(tx)
        for number in range(25):
            tx.execute(
                "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
                "VALUES (%s, %s, 'version_withdrawn', 'ops')",
                (f"a_{number:02}" if number else _DATASET, f"cv_{number:032x}"),
            )

    (refusal,) = [
        each
        for each in verify_compatible(connect=connect_live, other=migrate.migration_manifest())
        if each.code == "withheld_contents_present"
    ]

    (check,) = [each for each in migrate.V2_STATE[_BOOKKEEPING_TABLE] if each.code == refusal.code]
    with store.transaction() as tx:
        counted = tx.fetch_one(check.sql)
    assert counted == {"count": refusal.count} == {"count": 25}
    assert [each["dataset"] for each in refusal.datasets] == [f"a_{n:02}" for n in range(1, 21)]
    assert {each["withheld_by"] for each in refusal.datasets} == {"block"}
    assert all("admin lift-block" in each["next"] for each in refusal.datasets)


@pytest.mark.parametrize(
    ("headed", "built"),
    [(True, "spec_x"), (False, "spec_x"), (True, "spec_y")],
    ids=["head", "no-head", "head-of-the-id-served-now"],
)
def test_a_dataset_behind_api_is_counted_after_the_lift_until_a_clean_version(store, headed, built):
    """The count is that of the datasets Search withholds, by the same rule."""
    clean = (built, "cv_" + "4" * 32)

    def withheld() -> list[tuple[str, str]]:
        refusals = verify_compatible(connect=connect_live, other=migrate.migration_manifest())
        named = [
            (each["dataset"], each["withheld_by"])
            for refusal in refusals
            if refusal.code == "withheld_contents_present"
            for each in refusal.datasets
        ]
        with store.transaction() as tx:
            assert [each.id for each in v2.read_withdrawn_datasets(tx)] == [one for one, _ in named]
        return named

    with store.transaction() as tx:
        _revocation(tx)
        if headed:
            tx.execute(
                "INSERT INTO datasets.subject_head (subject_id, content_version, confirmed_at, "
                "materialised_at) SELECT subject_id, content_version, now(), now() "
                "FROM datasets.version_record"
            )
    assert withheld() == []
    with store.transaction() as tx:
        _block(tx)
        tx.execute(
            "UPDATE datasets.dataset_block SET lifted_at = now(), lifted_by = 'ops', "
            "lift_reason = 'corrected'"
        )
    assert withheld() == [("spec_x", "withdrawn_latest_version")]
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
            "schema_version, immutable_body, recorded_at) VALUES (%s, 'spec', %s, 1, '{}', now())",
            clean,
        )
        if headed:
            tx.execute(
                "INSERT INTO datasets.subject_head (subject_id, content_version, confirmed_at, "
                "materialised_at) VALUES (%s, %s, now(), now()) ON CONFLICT (subject_id) "
                "DO UPDATE SET content_version = excluded.content_version",
                clean,
            )
        if built != "spec_x":
            for each in ("spec_x", built):
                tx.execute(
                    "INSERT INTO datasets.spec_registry (spec_id, identity_version, "
                    "identity_bytes, identity_digest) VALUES (%s, 'spec1', '{}', '')",
                    (each,),
                )
            tx.execute(
                "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) "
                "VALUES ('spec_x', %s)",
                (built,),
            )
    assert withheld() == []


@pytest.mark.parametrize(
    ("withdrawn", "read", "counted"),
    [
        (False, "1 minute", []),
        (False, "-1 minute", ["spec_x"]),
        (True, "1 minute", ["spec_x", _DATASET]),
    ],
    ids=["built-since", "built-before", "withdrawn"],
)
def test_a_dataset_behind_api_is_counted_until_v2_has_a_sound_version(
    store, withdrawn, read, counted
):
    """The deploy check and Search count the same ones, by the `/v2` dataset the id map gives."""
    with store.transaction() as tx:
        _withdrawn_head(tx)
        if not withdrawn:
            tx.execute("DELETE FROM datasets.withdrawal")
        _revocation(tx)
        tx.execute("UPDATE datasets.v2_dataset SET head_read_at = now() + %s::interval", (read,))
        tx.execute(
            "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
            "VALUES ('spec_x', %s, 'spec_v1', 'single')",
            (_DATASET,),
        )

    named = [
        each["dataset"]
        for refusal in verify_compatible(connect=connect_live, other=migrate.migration_manifest())
        if refusal.code == "withheld_contents_present"
        for each in refusal.datasets
    ]

    with store.transaction() as tx:
        assert sorted(each.id for each in v2.read_withdrawn_datasets(tx)) == sorted(named)
    assert sorted(named) == sorted(counted)


def test_a_count_that_cannot_be_read_stops_the_deploy(store, tmp_path, capsys):
    """The migrator cannot read the blocks, so the check approves nothing and names the read."""
    with store.transaction() as tx:
        tx.execute("ALTER TABLE datasets.dataset_block RENAME COLUMN lifted_at TO lifted")
    path = tmp_path / "other.json"
    path.write_text(
        json.dumps(
            {
                "bookkeeping_table": _BOOKKEEPING_TABLE,
                "migrations": migrate.migration_manifest(),
                "honours": [_API],
            }
        )
    )

    ran = run_compatibility_check(
        other_manifest=path,
        connect=connect_live,
        migrations_dir=migrate.MIGRATIONS_DIR,
        bookkeeping_table=_BOOKKEEPING_TABLE,
    )

    (line,) = _lines(capsys)
    assert ran == migrate.UNCHECKED_EXIT
    assert line["unchecked"] == "store_unreadable"
    assert "withheld_contents_present" in line["error"]


def _unreleased_version(store: LiveDatasetStore) -> None:
    with store.transaction() as tx:
        _v2_version(tx)
        tx.execute("UPDATE datasets.v2_version SET release = NULL")


def _tie_1021_with_1020(store: LiveDatasetStore) -> None:
    with store.transaction() as tx:
        tx.execute(
            f"UPDATE {_BOOKKEEPING_TABLE} SET applied_at = (SELECT applied_at FROM "
            f"{_BOOKKEEPING_TABLE} WHERE version = '1020_v2_component_settlement.sql') "
            "WHERE version = '1021_v2_live_components.sql'"
        )


@pytest.mark.parametrize(
    ("seed", "lacked", "expected"),
    [
        (
            _unreleased_version,
            _from("1007"),
            ("precondition_rows", "1007_v2_version_release_nullable.sql", 1),
        ),
        (
            _tie_1021_with_1020,
            _from("1021"),
            ("history_ambiguous", "1021_v2_live_components.sql", None),
        ),
    ],
    ids=["precondition", "history"],
)
def test_a_v2_image_is_refused_by_preconditions_and_history(store, seed, lacked, expected):
    seed(store)
    other = _head_without(migrate.MIGRATIONS_DIR, *lacked)

    refusals = verify_compatible(connect=connect_live, other=other)

    assert [(r.code, r.subject, r.count) for r in refusals] == [expected]


def test_the_check_reads_in_a_read_only_session(store, monkeypatch, capsys):
    """A state check that writes fails inside the session, and the run is unchecked."""
    writing = migrate.StateCheck(
        "writes", "1000_memo.sql", "SELECT count(*) FROM (SELECT nextval('datasets.memo_purges')) s"
    )
    monkeypatch.setitem(migrate.V2_STATE, _BOOKKEEPING_TABLE, (writing,))

    ran = run_compatibility_check(
        other_manifest=_PRE_V2[_BOOKKEEPING_TABLE],
        connect=connect_live,
        migrations_dir=migrate.MIGRATIONS_DIR,
        bookkeeping_table=_BOOKKEEPING_TABLE,
    )

    line = json.loads(capsys.readouterr().out)
    assert ran == migrate.UNCHECKED_EXIT
    assert line["unchecked"] == "store_unreadable"
    assert line["error"] == "ProgrammingError step='check writes' sqlstate=25006"


@pytest.mark.parametrize(
    ("module", "prefix"),
    [(migrate, "DATASET_STORE_"), (presentation_migrate, "PRESENTATION_STORE_")],
    ids=["datasets", "presentation"],
)
def test_each_module_runs_the_check_from_its_command_line(
    store, module, prefix, monkeypatch, capsys
):
    for name, value in live_params().items():
        monkeypatch.setenv(prefix + name.removeprefix("DATASET_STORE_"), value)
    table = module._BOOKKEEPING_TABLE
    monkeypatch.setenv("OTHER_MANIFEST", _PRE_V2[table].read_text())

    by_file = module.main(["verify-compatible", "--other-manifest", str(_PRE_V2[table])])
    by_env = module.main(["verify-compatible", "--other-manifest-env", "OTHER_MANIFEST"])

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert (by_file, by_env) == (0, 0)
    assert [line["compatible"] for line in lines] == [True, True]
    assert {line["store"] for line in lines} == {table}
