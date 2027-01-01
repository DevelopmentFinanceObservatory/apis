# DFO APIs developer commands. Override a variable on the command line:
#   just PORT=9000 dev
#   just DEPLOY_ENV=prod deploy

IMAGE_NAME := "dfo-apis"
IMAGE_TAG  := "latest"
IMAGE      := IMAGE_NAME + ":" + IMAGE_TAG
DOCKERFILE := "Dockerfile"
ENV_FILE   := ".env"
ENV_SAMPLE := ".env.example"
GCP_PROJECT := "dev-fin-observatory"

# Host port for the dev server and for run-local.
PORT := "8083"

# dfo-dev serves the V2 surface the engine targets. Prod (datacommons.one.org) serves the legacy
# one.
SEARCH_GRAPH_BASE := env_var_or_default("SEARCH_GRAPH_BASE", "https://dfo-dev-dc-datacommons-service-zms5lj4zhq-nn.a.run.app")

# Matches ci.yml's UV_SYNC_ARGS, so a green `just check` predicts a green CI run.
SYNC_ARGS := "--frozen --extra engine --extra eval --extra datasets --extra graph"

# Selects the image tag prefix (dfo-<tier>-<sha>) and the branch `deploy` expects to be on.
DEPLOY_ENV := "dev"

_default:
    @just --list --unsorted

# ── Setup & Configuration ────────────────────────────

# First-time setup: create the env file, sync dependencies, install pre-commit hooks
setup: env
    #!/usr/bin/env bash
    set -euo pipefail
    echo "Syncing dependencies..."
    uv sync {{SYNC_ARGS}}
    echo ""
    # The hooks run `ty`, which resolves imports against .venv, so the extras are synced first.
    echo "Installing pre-commit hooks..."
    uv run pre-commit install
    echo ""
    echo "Setup complete. Run 'just dev' to start the Search API."

# Create the local env file (fetches the Gemini key from Secret Manager, prompts as fallback)
env:
    #!/usr/bin/env bash
    set -euo pipefail
    TARGET="{{ENV_FILE}}"
    SAMPLE="{{ENV_SAMPLE}}"
    if [ ! -f "$SAMPLE" ]; then
        echo "Error: $SAMPLE not found. Cannot create env file."
        exit 1
    fi
    if [ ! -f "$TARGET" ]; then
        echo "Copying $SAMPLE -> $TARGET..."
        cp "$SAMPLE" "$TARGET"
        echo ""
    fi
    current() {
        grep -s "^${1}=" "$TARGET" | head -1 | cut -d= -f2-
    }
    write() {
        local key="$1" value="$2"
        if grep -q "^${key}=$" "$TARGET" 2>/dev/null; then
            sed -i.bak "s|^${key}=$|${key}=${value}|" "$TARGET" && rm -f "${TARGET}.bak"
        else
            echo "${key}=${value}" >> "$TARGET"
        fi
    }
    echo "Checking environment variables..."

    # Never blocks: if the key cannot be resolved and nothing is typed at the prompt, the line is
    # left empty and the rest of the file is still written.
    if [ -n "$(current GEMINI_API_KEY)" ]; then
        echo "  GEMINI_API_KEY already set."
    else
        key=$(just _gemini-key)
        if [ -z "$key" ]; then
            read -rp "  Gemini API key (enter to skip): " key || true
        fi
        write GEMINI_API_KEY "$key"
        if [ -n "$key" ]; then
            echo "  Set GEMINI_API_KEY."
        else
            echo "  GEMINI_API_KEY left blank — the engine will not boot until it is set."
        fi
    fi

    # The Langfuse credentials are not in Secret Manager.
    for key in LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_PROJECT_ID; do
        if [ -n "$(current "$key")" ]; then
            echo "  $key already set."
        elif [ -n "${!key:-}" ]; then
            write "$key" "${!key}"
            echo "  $key taken from environment."
        else
            echo "  $key left blank (eval runs need it; the test suite does not)."
        fi
    done

    # Written out so that the graph a dev run reads is visible in the file.
    if [ -n "$(current SEARCH_GRAPH_BASE)" ]; then
        echo "  SEARCH_GRAPH_BASE already set."
    else
        echo "SEARCH_GRAPH_BASE={{SEARCH_GRAPH_BASE}}" >> "$TARGET"
        echo "  Set SEARCH_GRAPH_BASE to {{SEARCH_GRAPH_BASE}}."
    fi
    echo ""
    echo "$TARGET is ready. Run 'just dev' to start."

# Prints the key to stdout (empty if none), so progress and hints go to stderr.
[private]
_gemini-key:
    #!/usr/bin/env bash
    set -euo pipefail
    key="${GEMINI_API_KEY:-}"
    if [ -z "$key" ] && [ -f {{ENV_FILE}} ]; then
        # `|| true`: grep exits 1 when the env file has no GEMINI line.
        key=$(grep -s '^GEMINI_API_KEY=' {{ENV_FILE}} | head -1 | cut -d= -f2- || true)
    fi
    if [ -z "$key" ]; then
        echo "  GEMINI_API_KEY not in env or {{ENV_FILE}}; querying Secret Manager ({{GCP_PROJECT}})..." >&2
        if all=$(gcloud secrets list --project={{GCP_PROJECT}} --format="value(name)" 2>&1); then
            name=$(printf '%s\n' "$all" | grep -iE 'gemini|genai|llm' | head -1 || true)
            if [ -n "$name" ]; then
                key=$(gcloud secrets versions access latest --secret="$name" --project={{GCP_PROJECT}} 2>/dev/null || true)
                [ -n "$key" ] && echo "  Got GEMINI_API_KEY from Secret Manager ($name)." >&2
            else
                echo "  No secret matching gemini/genai/llm. Available secrets:" >&2
                printf '%s\n' "$all" | sed 's/^/    /' >&2
            fi
        else
            echo "  gcloud could not list secrets:" >&2
            printf '%s\n' "$all" | sed 's/^/    /' >&2
            echo "  -> run 'gcloud auth login' and confirm access to {{GCP_PROJECT}}, then retry." >&2
        fi
    fi
    printf '%s' "$key"

# ── Development ──────────────────────────────────────

# The default graph is a Cloud Run service that needs an ID token, which user credentials cannot
# mint. Impersonate a service account:
#   gcloud auth application-default login --impersonate-service-account=<sa>
# docs/development.md, "First-party calls to a local app", covers calls from a local website.
#
# Hot-reload the Search API on the host (uvicorn --reload)
dev: (_dev "dfo_apis.app:create_v2_app")

# Anyone who can reach the port has every grant, so the app listens on this machine alone and
# refuses to start on Cloud Run.
#
# `just dev`, taking the unsigned tokens of the test service accounts (tests/service_accounts.py)
dev-test-accounts: (_dev "tests.service_accounts:create_local_app")

_dev APP:
    #!/usr/bin/env bash
    set -euo pipefail
    key=$(just _gemini-key)
    if [ -z "$key" ]; then
        echo "ERROR: no GEMINI_API_KEY (env, {{ENV_FILE}}, or Secret Manager) — see hints above." >&2
        exit 1
    fi
    # uv does not override the process env from --env-file.
    export GEMINI_API_KEY="$key"
    export SEARCH_GRAPH_BASE="{{SEARCH_GRAPH_BASE}}"
    source scripts/local_v2_env.sh
    # The app raises RuntimeError at startup without a resolvekit cache directory.
    if [ -z "${RESOLVEKIT_CACHE_DIR:-}" ]; then
        export RESOLVEKIT_CACHE_DIR="{{justfile_directory()}}/runs/dev_resolvekit"
        mkdir -p "$RESOLVEKIT_CACHE_DIR"
    fi
    echo "Search API (reload) → http://localhost:{{PORT}}/v2"
    echo "  graph: {{SEARCH_GRAPH_BASE}}"
    exec uv run {{SYNC_ARGS}} \
        uvicorn --factory {{APP}} --reload --host 127.0.0.1 --port {{PORT}} \
        --log-config log-config.json

# ── Quality ──────────────────────────────────────────

# Extra args go to pytest and run exactly what they name.
#
# Run the tests affected by changes since the last run (offline, against recorded fixtures)
test *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    # A targeted run stays serial for clean output and a working pdb.
    if [ -n "{{ARGS}}" ]; then
        uv run {{SYNC_ARGS}} pytest -q {{ARGS}}
        exit
    fi
    # testmon reads Python only, so the run covers the whole suite whenever any non-Python file in
    # the repo (fixtures, SQL, YAML, uv.lock) differs from the last finished run, compared by
    # content hash in .testmondata-inputs.
    inputs=$(uv run {{SYNC_ARGS}} python - <<'PY'
    import hashlib, pathlib, subprocess

    digest = hashlib.sha256()

    def add_tree(root, keep):
        listing = subprocess.run(
            ["git", "-C", root, "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            capture_output=True, check=True,
        ).stdout.decode()
        for name in sorted(n for n in listing.split("\0") if n and keep(n)):
            digest.update(name.encode() + b"\0")
            path = pathlib.Path(root, name)
            if path.is_file():
                with path.open("rb") as f:
                    digest.update(hashlib.file_digest(f, "sha256").digest())

    add_tree(".", lambda name: not name.endswith(".py"))
    print(digest.hexdigest())
    PY
    )
    if [ -f .testmondata ] && [ "$inputs" = "$(cat .testmondata-inputs 2>/dev/null)" ]; then
        select=--testmon
    else
        echo "just test: non-Python inputs changed since the last run; running the whole suite"
        select=--testmon-noselect
    fi
    status=0
    uv run {{SYNC_ARGS}} pytest -q -n auto "$select" || status=$?
    # Exit 0 or 1 means the run finished, so .testmondata covers these inputs.
    if [ "$status" -le 1 ]; then
        echo "$inputs" > .testmondata-inputs
    fi
    exit "$status"

# Regenerate tests/fixtures/chart_count_vectors.json, the limit counts of sample chart requests
count-vectors:
    #!/usr/bin/env bash
    set -euo pipefail
    uv run {{SYNC_ARGS}} python -m tests.data_tools.assembler.count_vectors

# Run contract checks with the same package boundaries as CI.
contract-test:
    #!/usr/bin/env bash
    set -euo pipefail
    uv run {{SYNC_ARGS}} bash contract/tools/validate_all.sh
    uv run {{SYNC_ARGS}} bash contract/tools/check_preview.sh
    for package in spec-kit frame-grammar client-contract descriptions provenance-docs dfo-spec-kit-components; do
        (cd "packages/$package" && "$OLDPWD/.venv/bin/python" -m pytest -q -o addopts=)
    done
    uv run {{SYNC_ARGS}} pytest -q -n auto contract/tools/tests

# Run the whole suite in parallel without testmon's selection.
test-all:
    #!/usr/bin/env bash
    set -euo pipefail
    just contract-test
    uv run {{SYNC_ARGS}} pytest -q -n auto

# DFO_SDMX_LIVE_REQUIRED makes a missing base a failure and not a silent skip. SEARCH_GRAPH_TOKEN
# comes from the environment or {{ENV_FILE}}.
#
# Run the dfo_data_tools.datacommons.sdmx live suite against the graph of `just dev`
sdmx-live *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    token="${SEARCH_GRAPH_TOKEN:-}"
    if [ -z "$token" ] && [ -f {{ENV_FILE}} ]; then
        # `|| true`: grep exits 1 when the env file has no such line.
        token=$(grep -s '^SEARCH_GRAPH_TOKEN=' {{ENV_FILE}} | head -1 | cut -d= -f2- || true)
    fi
    export DFO_SDMX_LIVE_BASE="{{SEARCH_GRAPH_BASE}}/core/api"
    export DFO_SDMX_LIVE_TOKEN="$token"
    export DFO_SDMX_LIVE_REQUIRED=1
    echo "SDMX live → $DFO_SDMX_LIVE_BASE"
    uv run {{SYNC_ARGS}} pytest -q tests/data_tools/datacommons/sdmx/test_live.py {{ARGS}}

# Lint and check formatting, exactly as CI does
lint:
    uv run {{SYNC_ARGS}} ruff check .
    uv run {{SYNC_ARGS}} ruff format --check .

# Apply lint fixes and format in place
format:
    uv run {{SYNC_ARGS}} ruff check --fix .
    uv run {{SYNC_ARGS}} ruff format .

# Type-check src/ with ty
typecheck:
    uv run {{SYNC_ARGS}} ty check

# Check the layer contracts in .importlinter, as CI does
lint-imports:
    uv run {{SYNC_ARGS}} lint-imports

# Smoke-check the standalone dfo-data-tools install, built from HEAD
smoke:
    scripts/smoke_package_install.sh

# Keep the versions equal to ci.yml's workflow-lint job. Needs Docker and uv.
#
# Lint the GitHub workflows
workflow-lint:
    docker run --rm --volume "$PWD:/repo" --workdir /repo rhysd/actionlint:1.7.12@sha256:b1934ee5f1c509618f2508e6eb47ee0d3520686341fec936f3b79331f9315667 -color
    uvx zizmor==1.33.1 --offline --min-severity low .github

# CI also builds the image and checks the datasets and graph extras on their own.
#
# Run the CI checks one after another
check:
    #!/usr/bin/env bash
    set -euo pipefail
    just lint
    just typecheck
    just lint-imports
    just workflow-lint
    # `-n auto` is here and not in addopts, where it would also apply to a targeted `just test`.
    just contract-test
    uv run {{SYNC_ARGS}} pytest -q -n auto
    just smoke

# ── Migrations ────────────────────────────────────────

# Forward only: fix a bad migration with a new one. Needs a .env file (`just env`).
#
# Apply pending forward migrations of the dataset store (deploy/postgres.md)
migrate:
    uv run --env-file {{ENV_FILE}} {{SYNC_ARGS}} python -m dfo_apis.stores.database.migrate up

# Uses the PRESENTATION_STORE_* credentials and the `presentation` database.
#
# Apply pending forward migrations of the presentation store (deploy/postgres.md)
migrate-presentation:
    uv run --env-file {{ENV_FILE}} {{SYNC_ARGS}} python -m dfo_apis.presentation.store.migrate up

# Needs network access to the real instance, or DATASET_STORE_HOST and
# DATASET_STORE_RUNTIME_DB_PASSWORD for a local Postgres.
#
# Prove the runtime role's connection to the dataset store works
dataset-store-smoke:
    uv run --env-file {{ENV_FILE}} {{SYNC_ARGS}} python -m dfo_apis.stores.database.smoke

# Serves on 127.0.0.1:58083 with no GCP (scripts/local-stack/README.md).
#
# Run the local stack: CMD is up, seed, smoke-v2, down or status
local-stack CMD:
    scripts/local-stack/stack.sh {{CMD}}

# ── Eval cases & evals ──────────────────────────────

# Validate corpus/*.yaml and corpus/families/*.yaml, and list the cases that cannot gate
corpus-check *ARGS:
    uv run {{SYNC_ARGS}} python scripts/eval_corpus.py check {{ARGS}}

# Print the JSON schema of a case file, generated from search.eval.cases.Case
corpus-schema:
    uv run {{SYNC_ARGS}} python scripts/eval_corpus.py schema

# Reads the measure labels from the release at GRAPH_RELEASE_URI.
#
# Trim a sentence panel run (a directory of raw-*.jsonl) into tests/fixtures/sentence_panel
sentence-golden RUN:
    uv run {{SYNC_ARGS}} python scripts/sentence_golden.py {{RUN}}

# Needs LANGFUSE_PROJECT_ID. Pass --nightly URL [--summary FILE] [--records DIR] to also run the
# nightly on the app at URL, with --test-accounts for an app of `just eval-app`. The nightly exits
# 0, 1 or 3, and 2 on a setup error.
#
# Mirror corpus/*.yaml to the Langfuse datasets. Live; reads credentials from the env file
eval-sync *ARGS: _check-env
    uv run --env-file {{ENV_FILE}} {{SYNC_ARGS}} \
        python -m search.eval.sync {{ARGS}}

# Exits 0 with nothing to review, 1 with findings, 2 on a setup error and 3 on infrastructure
# failure. Add --test-accounts when both apps are of `just eval-app`.
#
# Run the paired gate: score every eligible case on two running apps, head against base
eval-paired HEAD_URL BASE_URL BASE_REF *ARGS:
    uv run {{SYNC_ARGS}} python scripts/eval_paired.py \
        --head-url {{HEAD_URL}} --base-url {{BASE_URL}} --base-ref {{BASE_REF}} {{ARGS}}

# Filter with --case <id> (repeatable) or --file <stem>. --samples N sets the samples per case.
# Add --test-accounts for an app of `just eval-app`.
#
# Score eligible cases on one running app and print every failing check per case
eval-run URL *ARGS:
    uv run {{SYNC_ARGS}} python scripts/eval_paired.py --single-url {{URL}} {{ARGS}}

# Needs GEMINI_API_KEY, GRAPH_RELEASE_URI and ORIGIN_CATALOGUE_URI in the environment. The app
# takes the unsigned tokens that `eval-run --test-accounts` sends.
#
# Serve the app with the eval profile: no response cache and no LLM memo
eval-app PORT:
    #!/usr/bin/env bash
    set -euo pipefail
    : "${GEMINI_API_KEY:?set GEMINI_API_KEY in the environment}"
    export SEARCH_RESPONSE_CACHE_ENABLED=false
    export SEARCH_LLM_MEMO_MAX_BYTES=0
    export SEARCH_GRAPH_BASE="{{SEARCH_GRAPH_BASE}}"
    source scripts/local_v2_env.sh
    if [ -z "${RESOLVEKIT_CACHE_DIR:-}" ]; then
        export RESOLVEKIT_CACHE_DIR="{{justfile_directory()}}/runs/dev_resolvekit"
        mkdir -p "$RESOLVEKIT_CACHE_DIR"
    fi
    echo "Search API (eval profile) → http://127.0.0.1:{{PORT}}/v2"
    exec uv run {{SYNC_ARGS}} \
        uvicorn --factory tests.service_accounts:create_local_app --host 127.0.0.1 --port {{PORT}} \
        --log-config log-config.json

# Needs GEMINI_API_KEY, SEARCH_GRAPH_BASE, GRAPH_RELEASE_URI and ORIGIN_CATALOGUE_URI in the
# environment, and SEARCH_GRAPH_TOKEN where the graph asks for one. Pass --file <corpus stem> and
# --ids <ids>.
#
# Record the graph, SDMX and LLM fixtures of corpus cases from live services (tests/fixtures/record.py)
record-fixtures *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    : "${GEMINI_API_KEY:?set GEMINI_API_KEY in the environment}"
    : "${SEARCH_GRAPH_BASE:?set SEARCH_GRAPH_BASE in the environment}"
    : "${GRAPH_RELEASE_URI:?set GRAPH_RELEASE_URI in the environment}"
    : "${ORIGIN_CATALOGUE_URI:?set ORIGIN_CATALOGUE_URI in the environment}"
    if [ -z "${RESOLVEKIT_CACHE_DIR:-}" ]; then
        export RESOLVEKIT_CACHE_DIR="{{justfile_directory()}}/runs/dev_resolvekit"
        mkdir -p "$RESOLVEKIT_CACHE_DIR"
    fi
    uv run {{SYNC_ARGS}} python -m tests.fixtures.record {{ARGS}}

# ── Container ────────────────────────────────────────

# Build the image for linux/amd64 (the Cloud Run target).
build:
    @echo "Building {{IMAGE}} from {{DOCKERFILE}} for linux/amd64..."
    docker buildx build --platform linux/amd64 --provenance=false --load --tag {{IMAGE}} -f {{DOCKERFILE}} .

# --read-only --tmpfs /tmp matches Cloud Run's filesystem. Without them a local run masks a
# read-only startup failure and rewrites the baked resolvekit cache back to WAL.
#
# Run the built image locally with the env file (container 8080 -> the dev PORT)
run-local: _check-env
    docker run --rm -it --init \
        --read-only --tmpfs /tmp \
        --env-file {{ENV_FILE}} \
        -p {{PORT}}:8080 \
        {{IMAGE}}

# Alias for run-local (familiar shorthand)
run: run-local

# Show branch, remote, built images, and env file status
status:
    #!/usr/bin/env bash
    echo "Git branch:"
    git branch --show-current
    echo ""
    echo "Remote:"
    git remote -v
    echo ""
    echo "Docker images:"
    docker images | grep -E "{{IMAGE_NAME}}|REPOSITORY" || echo "  (none found)"
    echo ""
    echo "Env file:"
    if [ -f "{{ENV_FILE}}" ]; then echo "  ok {{ENV_FILE}}"; else echo "  missing {{ENV_FILE}} (run 'just env')"; fi

# Remove built images and local caches
clean:
    #!/usr/bin/env bash
    docker images --filter "reference={{IMAGE_NAME}}" -q | sort -u | xargs -r docker rmi -f 2>/dev/null || true
    rm -rf .pytest_cache .ruff_cache .testmondata*
    echo "Cleaned."

# ── Deploying ────────────────────────────────────────

# Build and tag an immutable dfo-<tier>-<sha> image (dev, or `just DEPLOY_ENV=prod deploy`)
deploy: build
    #!/usr/bin/env bash
    set -euo pipefail
    TIER="{{DEPLOY_ENV}}"
    SHA=$(git rev-parse --short HEAD)
    BRANCH=$(git rev-parse --abbrev-ref HEAD)

    case "$TIER" in
        dev)  EXPECTED=dev ;;
        prod) EXPECTED=main ;;
        *)    EXPECTED="" ;;
    esac
    if [ -n "$EXPECTED" ] && [ "$BRANCH" != "$EXPECTED" ]; then
        echo "WARNING: DEPLOY_ENV=$TIER expects branch '$EXPECTED' but you are on '$BRANCH'." >&2
    fi

    # A prod image must be reproducible from a committed sha.
    if ! git diff --quiet || ! git diff --cached --quiet; then
        if [ "$TIER" = prod ]; then
            echo "ERROR: uncommitted changes present. Commit before cutting a prod image." >&2
            exit 1
        fi
        echo "WARNING: uncommitted changes present — tagging $SHA from a dirty tree." >&2
    fi

    REF="{{IMAGE_NAME}}:dfo-$TIER-$SHA"
    echo "Tagging {{IMAGE}} -> $REF"
    docker tag {{IMAGE}} "$REF"
    echo ""
    echo "Built and tagged: $REF"
    echo "This is a local tag for hand testing only -- it is never pushed."
    echo "The real deploy path is .github/workflows/deploy-dev.yml, which builds,"
    echo "pushes, and points Cloud Run at a fresh image on every push to dev."
    echo "See deploy/README.md for the vars/secrets it needs."

# ── Internal ─────────────────────────────────────────

_check-env:
    #!/usr/bin/env bash
    if [ ! -f "{{ENV_FILE}}" ]; then
        echo "Error: {{ENV_FILE}} not found."
        echo "Run 'just setup' or 'just env' first."
        exit 1
    fi
