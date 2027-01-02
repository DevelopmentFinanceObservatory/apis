# Postgres

The apis service, the datasets worker and the maintenance job use two databases on one shared Cloud SQL instance. `datasets` belongs to `dfo_apis.stores.database`, and `presentation`, which has components and shares, to `dfo_apis.presentation.store`.

Infra creates the instance, the databases and the roles, in its `platform`, `dcp` and `apis` stacks. This repository has the migrations, in the `migrations/` directory of each package, and they grant the roles their privileges.

## Decisions

- **Two roles per database.** A migrator owns the tables and logs in with a password. The runtime role logs in through IAM and has only the privileges the migrations grant. Migrations need its name for those grants and never log in as it.
- **Migrations only go forward.** Fix a bad one with a new file. The runner refuses an applied file that has changed or gone missing.
- **The migration jobs do not retry.** A failed attempt can leave the database in an unknown state, so a person reads the log first.
- **Migration jobs connect directly to the instance's private address.** The Cloud SQL connector gives a password login nothing. So a migration that works says nothing about the runtime role's IAM login.
- **Each database records its own migrations**, in `datasets.dataset_store_schema_migrations` and `presentation.presentation_store_schema_migrations`.

## Migrations

Each deploy runs both jobs on the new image, the datasets one first, before the service moves to it. With nothing to apply they exit 0. A failure stops the deploy with the service on its current image. A rollback runs neither.

| Job                        | Command                                            | Database       |
| -------------------------- | -------------------------------------------------- | -------------- |
| `JOB_DATASETS_MIGRATE`     | `python -m dfo_apis.stores.database.migrate up`    | `datasets`     |
| `JOB_PRESENTATION_MIGRATE` | `python -m dfo_apis.presentation.store.migrate up` | `presentation` |

Some migrations need a step from you before the deploy:

- `0054_reference_gate_reader.sql` and the presentation store's `0021_reference_gate_reader.sql` grant to the role `reference_gate_reader`. Apply infra's apis stack first, since it creates the role. Without it the migration fails, and the next `up` applies it.
- `1016_v2_id_map_pinned_move.sql` and `1017_v2_version_write.sql` need the maintenance schedules paused, which the workflow does not do. Before the deploy, pause `<namespace>-datasets-sweep`, `-age-operations` and, where it exists, `-recover` with `gcloud scheduler jobs pause NAME --location="$REGION" --project="$PROJECT_ID"`, and let running executions of `JOB_DATASETS_MAINTENANCE` end. Resume them only once "Move traffic to the candidate revision" has succeeded, since 1017 drops a column that the older image writes.

### When a migration job fails

Read the execution's log. It prints `applied: <files>` or `nothing to apply` when it succeeds. Fix the cause, with a new migration if the SQL is at fault, and deploy again.

To check that the datasets migrator has its privileges, run this as the migrator. Both values must be `true`.

```sql
SELECT has_database_privilege(current_user, 'datasets', 'CREATE'),
       pg_has_role(current_user, 'cloudsqlsuperuser', 'member');
```

### Run a migration outside a deploy

Point the job at an image tagged with a full commit SHA, then execute it. **Use a real application image.** A placeholder image exits 0 and applies nothing.

```bash
IMAGE="$REGION-docker.pkg.dev/$PROJECT_ID/$AR_REPO/dfo-apis:<full commit sha>"
gcloud run jobs update "$JOB_DATASETS_MIGRATE" --image="$IMAGE" \
  --args=-m,dfo_apis.stores.database.migrate,up --region="$REGION" --project="$PROJECT_ID"
gcloud run jobs execute "$JOB_DATASETS_MIGRATE" --region="$REGION" --project="$PROJECT_ID" --wait
```

For the presentation store, use `JOB_PRESENTATION_MIGRATE` and `dfo_apis.presentation.store.migrate`.

If the image is not in Artifact Registry, build it first. Without the two `false` flags Cloud Run rejects the image, with `Container manifest type 'application/vnd.oci.image.index.v1+json' must support amd64/linux`.

```bash
docker buildx build --platform linux/amd64 --provenance=false --sbom=false --push --tag "$IMAGE" -f Dockerfile .
```

## Connection budget

Every process that loads the Presentation surface opens two pools, because it reads stored versions from `datasets` too. Its connections are `DATASET_STORE_POOL_SIZE` (10) plus `PRESENTATION_STORE_POOL_SIZE` (2), times the service's most instances. The website and the AI service share the same instance.

Infra keeps the sum beside `max_connections` in `infra/stacks/platform/main.tf`. **Before you raise a pool size or an instance count, update that sum and check that it fits.** The dataset pool also has a minimum: the service refuses to start when it is too small for the builds its memory budget admits, and the error gives the number.

## When the service cannot connect

The instance has no public address. It is reachable only from the networks infra gives an endpoint, so not from a laptop.

The runtime role connects through the Cloud SQL connector, which looks up the instance's private DNS name. From the apis network, check that the name resolves. Take it from the instance's `dns_name`, and do not put it together by hand:

```bash
getent hosts <dns_name>
```

`python -m dfo_apis.stores.database.smoke` logs in to `datasets` as the runtime role and runs `SELECT 1`. Run it where the settings below are set, or with `just dataset-store-smoke` for a local database.

## Run it locally

`just local-stack up` starts Postgres with both databases, the roles and every migration applied ([scripts/local-stack/README.md](../scripts/local-stack/README.md)). `just dev` uses it when no store is configured.

For a Postgres of your choice, such as `docker run --rm -p 5432:5432 -e POSTGRES_PASSWORD=<x> postgres:18`, create what the migrations expect:

```bash
psql -h 127.0.0.1 -U postgres -d postgres -v ON_ERROR_STOP=1 <<'SQL'
CREATE DATABASE datasets;
CREATE DATABASE presentation;
CREATE ROLE datasets_runtime LOGIN PASSWORD '<y>';
CREATE ROLE datasets_worker LOGIN PASSWORD '<z>';
CREATE ROLE presentation_runtime LOGIN PASSWORD '<y>';
CREATE ROLE reference_gate_reader NOLOGIN;
SQL
```

Set the host, migrator and runtime settings of both stores in `.env` (`just env` creates it), and `DATASET_STORE_WORKER_DB_USER=datasets_worker`. Then run `just migrate` and `just migrate-presentation`.

## Settings

Each variable exists as `DATASET_STORE_<name>` and `PRESENTATION_STORE_<name>`.

| Name                                       | Default                    | Meaning                                                                                                      |
| ------------------------------------------ | -------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `INSTANCE_CONNECTION_NAME`                 | none                       | Connects through the Cloud SQL connector, in place of a host and port. Leave it unset on the migration jobs. |
| `HOST`, `PORT`                             | `127.0.0.1`, `5432`        | A direct connection                                                                                          |
| `DATABASE`                                 | `datasets`, `presentation` |                                                                                                              |
| `RUNTIME_DB_USER`                          | none                       | The runtime role. The migration jobs need it too.                                                            |
| `RUNTIME_DB_PASSWORD`                      | none                       | For a direct connection only                                                                                 |
| `MIGRATOR_DB_USER`, `MIGRATOR_DB_PASSWORD` | none                       | The migrator                                                                                                 |
| `POOL_SIZE`                                | `10`, `2`                  | Connections per process                                                                                      |
| `CONNECT_TIMEOUT`                          | `30`                       | Seconds one attempt to connect may take                                                                      |

`DATASET_STORE_WORKER_DB_USER` is required by the datasets migration job alone, and names the worker's role, which becomes a member of the runtime role.

The Datasets surface needs the `DATASET_STORE` settings. The Presentation surface needs both sets, even with the Datasets surface off. Leave a surface off until its database is migrated and its settings are in place, or the service does not start. The [Datasets README](../src/dfo_apis/datasets/README.md) lists the other variables that surface requires.
