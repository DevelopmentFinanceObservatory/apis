# Base images are pinned by tag and multi-arch index digest, the digest taken
# from `docker buildx imagetools inspect <image>:<tag>`. Dependabot's docker
# ecosystem bumps tag and digest together.
#
# The uv binary comes from the distroless uv image at an exact version (uv's
# documented install pattern for a Dockerfile). Keep that version equal to
# every setup-uv `version:` in .github/workflows.
FROM --platform=linux/amd64 ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af AS uv

# Build stage: resolve the locked dependency set into a self-contained venv.
#
# The build stage uses the runtime stage's Debian image, so any extension built
# from an sdist links against the glibc the runtime ships. uv installs a managed
# CPython into /opt/uv-python rather than using the base image's interpreter,
# and both /opt/uv-python and the venv are copied to the runtime stage at
# identical paths, so the venv needs no relocation.
FROM --platform=linux/amd64 debian:bookworm-slim@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e AS build

COPY --from=uv /uv /uvx /bin/

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# uv needs git on PATH to resolve the dfo-evals git dependency, and git's
# own HTTPS transport needs ca-certificates to verify github.com -- neither
# ships in the base image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# --extra datasets pulls in dataset_store's driver so `dfo_apis.stores.database.smoke`/
# `.migrate` can run from this image via a one-off Cloud Run Job.
#
# Manifests first for layer caching; install deps without the workspace members.
COPY pyproject.toml uv.lock .python-version ./
COPY packages/dfo-data-tools/pyproject.toml packages/dfo-data-tools/
COPY packages/dfo-analysis-engine/pyproject.toml packages/dfo-analysis-engine/
COPY packages/client-contract/pyproject.toml packages/client-contract/
COPY packages/descriptions/pyproject.toml packages/descriptions/
COPY packages/dfo-spec-kit-components/pyproject.toml packages/dfo-spec-kit-components/
COPY packages/frame-grammar/pyproject.toml packages/frame-grammar/
COPY packages/provenance-docs/pyproject.toml packages/provenance-docs/
COPY packages/spec-kit/pyproject.toml packages/spec-kit/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv python install \
    && uv sync --no-install-workspace --extra engine --extra datasets --extra graph --no-default-groups --frozen

# Then the source; build and install the project non-editable.
COPY . ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --extra engine --extra datasets --extra graph --no-default-groups --frozen --no-editable

# Composes resolvekit's bundled geo packs into one store and converts every
# affected SQLite file to rollback-journal mode (see the script's own
# docstring for why: Cloud Run's read-only filesystem cannot open a WAL pack).
# Baking this in means dfo_data_tools.indexes.entity_resolution.shared.acquire_shared() hits the cache on
# every cold start. The dfo_graph pack holds the served graph release's entity
# records, so the process builds it at startup in the system temp space, which
# stays writable when the image runs read-only. The venv interpreter is called
# directly, not `uv run`, so nothing can re-resolve the locked environment.
ENV RESOLVEKIT_CACHE_DIR=/app/resolvekit-cache
RUN /app/.venv/bin/python scripts/warm_resolvekit_cache.py

# The managed CPython ships pip in its own site-packages, and pip vendors
# setuptools 70.3.0 (pkg_resources), which carries CVE-2025-47273. The venv has
# no pip and nothing at runtime installs packages, so the interpreter's pip is
# removed before /opt/uv-python is copied to the runtime stage.
RUN rm -rf /opt/uv-python/*/lib/python3*/site-packages/pip \
    /opt/uv-python/*/lib/python3*/site-packages/pip-*.dist-info

# Only the isolated rehearsal job builds this target. The serving image
# below copies from build, so it never installs the test dependencies.
FROM build AS rehearsal
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --extra engine --extra datasets --extra graph --extra eval --no-default-groups --group test
ENV RESOLVEKIT_OFFLINE=1
CMD ["/app/.venv/bin/python", "-m", "pytest", "-q", "-s", "tests/apis/e2e/test_v2_rehearsal.py"]

# Runtime stage: the interpreter, the venv, and the warmed resolvekit cache.
FROM --platform=linux/amd64 debian:bookworm-slim@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e AS runtime

# ca-certificates is required: every outbound call (the Data Commons graph, the
# Gemini API) is HTTPS and fails certificate verification without it.
#
# The --only-upgrade packages carry fixes the pinned base digest lacks:
# libpam-* (CVE-2025-6020), libzstd1 (CVE-2026-124851), zlib1g (CVE-2026-85091).
# Drop them once the pinned bookworm-slim digest includes the fixed versions.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && apt-get install -y --no-install-recommends --only-upgrade \
        libpam-modules libpam-modules-bin libpam-runtime libpam0g libzstd1 zlib1g \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /opt/uv-python /opt/uv-python
COPY --from=build /app/.venv /app/.venv
COPY --from=build /app/resolvekit-cache /app/resolvekit-cache
COPY log-config.json /app/log-config.json

WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    RESOLVEKIT_CACHE_DIR=/app/resolvekit-cache

# glibc keeps freed heap pages, so after a run of frame builds the process holds memory no frame
# uses, which the byte ledger (`dfo_apis.datasets.admission.ledger`) does not count. Mapping every allocation of
# 128 KiB or more on its own, unmapped when freed, and trimming the heap top past 128 KiB bound
# that. Over 20 builds of 100,000 to 250,000 rows on this base image, the process kept 514 to
# 534 MiB over idle after a minute with glibc's defaults, and 299 MiB with these two settings;
# its highest RSS fell from about 770 to 578 MiB. MALLOC_ARENA_MAX=2 kept 602 MiB.
ENV MALLOC_MMAP_THRESHOLD_=131072 \
    MALLOC_TRIM_THRESHOLD_=131072

RUN useradd --create-home --uid 1000 app
USER app

# The deploy workflow supplies this build argument as github.sha. It is
# baked into the image rather than set on the Cloud Run service because
# `infra` owns the service's own environment.
ARG DFO_BUILD_COMMIT=unknown
ENV DFO_BUILD_COMMIT=${DFO_BUILD_COMMIT}

EXPOSE 8080

# Cloud Run restarts crashed containers, so uvicorn runs in the foreground with
# no supervisor. exec keeps it as PID 1 so SIGTERM reaches it for graceful drain.
# The log config writes every log line as JSON for Cloud Logging
# (dfo_data_tools.platform.telemetry.cloud_logging).
CMD exec uvicorn --factory dfo_apis.app:create_app --host 0.0.0.0 --port "${PORT}" \
    --log-config /app/log-config.json
