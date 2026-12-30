# The settings a local app needs to serve `/v2`, sourced by `just dev` and `just eval-app` from
# the repository root with SEARCH_GRAPH_BASE set. A name the environment or `.env` sets keeps its
# value.
#
# The app reads and records definitions in the dataset store. With no store configured it is the
# Postgres of `just local-stack up`, migrated by that command. A store that `.env` or the
# environment names is used as it is, so the script prints which one the app writes to. The
# buckets, the worker and the task queue name nothing that exists, so a build that stores a file
# fails until `.env` names real ones. A bucket name with a dot has to be a domain its owner
# proves, and nobody can own one under `.invalid`.

in_env_or_dotenv() {
    [ -n "${!1+set}" ] || grep -qsE "^[[:space:]]*$1[[:space:]]*=" .env
}

default() {
    in_env_or_dotenv "$1" || export "$1=$2"
}

setting() {
    if [ -n "${!1+set}" ]; then
        printf '%s' "${!1}"
    else
        # The app takes the first line that sets a name, without the spaces around its value.
        sed -nE "s/^[[:space:]]*$1[[:space:]]*=[[:space:]]*(.*[^[:space:]])?[[:space:]]*$/\\1/p" .env 2>/dev/null |
            sed -n 1p || true
    fi
}

default DFO_V2_MOUNT_SERVICE 1
default DFO_V2_MOUNT_DATASETS 1
default DFO_V2_MOUNT_SEARCH 1
default DFO_V2_IDENTITY true
default DFO_DATASETS_SURFACE 1
default DFO_PUBLIC_SITE_URL http://localhost:3000
default DATASETS_GRAPH_BASE_URL "$SEARCH_GRAPH_BASE/core/api"
default DATASETS_SDMX_BASE_URL "$SEARCH_GRAPH_BASE/core/api"
default DATASETS_ARTIFACT_BUCKET_WORKING local-app-no-writes.invalid
default DATASETS_ARTIFACT_BUCKET_PINNED local-app-no-writes.invalid
default DFO_WORKER_URL http://127.0.0.1:9
default DFO_WORKER_INVOKER_SERVICE_ACCOUNT local-app-no-tasks@invalid.iam.gserviceaccount.com
default DFO_TASKS_QUEUE projects/local-app-no-tasks/locations/none/queues/none

# The app takes a blank name as unset, so one of these left blank names no store.
dataset_store="$(setting DATASET_STORE_INSTANCE_CONNECTION_NAME)"
dataset_store="${dataset_store:-$(setting DATASET_STORE_HOST)}"
if [ -z "$dataset_store" ]; then
    export DATASET_STORE_HOST=127.0.0.1
    default DATASET_STORE_PORT 55418
    default DATASET_STORE_DATABASE datasets
    default DATASET_STORE_RUNTIME_DB_USER datasets_runtime
    default DATASET_STORE_RUNTIME_DB_PASSWORD local-runtime
    echo "Dataset store: the local stack's Postgres on 127.0.0.1" >&2
else
    echo "Dataset store: $dataset_store, set by the environment or .env. The app writes to it." >&2
fi
