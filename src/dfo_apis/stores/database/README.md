# `dataset_store`

`dataset_store` is the Postgres persistence for the Datasets API: connections, the shared pool, forward-only migrations, and the records of specs, versions, jobs, holds and withdrawals in the `datasets` schema. Settings are `DATASET_STORE_*` (see `.env.example`). With `DATASET_STORE_INSTANCE_CONNECTION_NAME` set, connections use the Cloud SQL connector over Private Service Connect with IAM authentication. Otherwise they are plain TCP with a password. `python -m dfo_apis.stores.database.smoke` checks the runtime role's login.

## Connection budget

Every service on the Postgres instance shares one budget: the sum over services of pool size times most instances, plus a reserve for migrations and built-in users, is at most `max_connections`. Raising a pool size or an instance cap means checking the sum, which is written out beside `max_connections` in the infra repository's `infra/stacks/platform/main.tf`. Changing `max_connections` restarts the instance. A process that mounts Presentation has two pools, this one and the [presentation store's](../../presentation/store/README.md).

The Datasets byte ledger refuses a `DATASET_STORE_POOL_SIZE` below two connections for each frame holder it admits, plus two (`check_pool_covers_holders`). A borrower that finds the pool empty waits up to 30 seconds and then answers a retryable 503.

## Migrations

`just migrate` (`python -m dfo_apis.stores.database.migrate up`) logs in with `DATASET_STORE_MIGRATOR_DB_USER` and `DATASET_STORE_MIGRATOR_DB_PASSWORD`, and needs `DATASET_STORE_RUNTIME_DB_USER` for the grants.

- Never edit, rename or remove an applied migration: the runner compares SHA-256 digests and raises `MigrationChecksumError`. Add a new file.
- An earlier image may run beside a migration only if `_ROLLBACK_SAFE` in `migrate.py` has its digest. Review the SQL against the earlier image first, and ship the entry before the file. Without it, `verify-compatible` refuses with `migration_unapproved` ([deploy runbook](../../../../deploy/README.md)).
- Each file runs in one `execute` with no parameters, because splitting on semicolons would break string literals.

## Decisions

- **Errors keep only naming fields.** Postgres messages, details and statements can quote row values.
- **Idle connections are checked or dropped,** because Cloud Run freezes containers: a probe after 60 seconds idle, a discard after 300.
- **Two private pg8000 contracts are patched** to keep error fields out of logs and to make each statement one round trip. A pg8000 upgrade can break either, and connecting then fails.
- **One retention lock orders commits against takedown.** Commits that assume a version is available take it shared, takedown exclusive (`v2_versions.lock_retention`).
- **A takedown blocks datasets, ids and rows.** A `dataset_block` stops a later build publishing the withdrawn figures under another `cv_`, and only `lift` removes it. Withheld rows stop the same wrong row reaching another dataset that covers its place and year. A lift frees ids made from a root once every block of the root is lifted, and an id with withdrawn rows only by name. A freed id stays closed until a build issues it.

## Traps

- **Lock order.** A share slot lock comes first, then the retention lock, then version write locks (`write_grants.register`), then rows. Make no object call while holding the retention lock.
- Deleting a definition (`v2_versions.delete_definition`) and reading a definition's inputs (`specs/registry.py`) lock version rows before dataset rows.
- In SQL, `%s` is a placeholder outside quotes, and a literal per cent outside quotes is `%%`. Always write the `datasets.` prefix.

## Tests

Live tests need a migrated database:

```sh
DFO_DATASET_STORE_LIVE_DSN="postgresql://postgres:postgres@127.0.0.1:5432/datasets" pytest tests/apis/stores/database/test_live.py
```

Each test clones it, so the role needs `CREATEDB` and a login on `postgres`, and nothing else may be connected. Add a new live test file to `.github/workflows/migrations.yml`, or `tests/ci/test_live_tests_run_in_ci.py` fails.
