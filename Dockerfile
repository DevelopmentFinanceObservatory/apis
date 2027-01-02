# Base images are pinned by tag and multi-arch index digest (`docker buildx imagetools inspect
# <image>:<tag>`), which Dependabot bumps together. Keep the uv version equal to every setup-uv
# `version:` in .github/workflows.
FROM --platform=linux/amd64 ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af AS uv

# The build stage uses the runtime stage's Debian image, so an extension built from an sdist links
# against the glibc the runtime ships. /opt/uv-python and the venv are copied to the runtime stage
# at identical paths, so the venv does not need relocation.
FROM --platform=linux/amd64 debian:bookworm-slim@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e AS build

COPY --from=uv /uv /uvx /bin/

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# uv needs git for the dfo-evals git dependency, and git needs ca-certificates to verify
# github.com.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Manifests first for layer caching. `--extra datasets` brings the driver that the migration jobs,
# which run this image, need.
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

COPY . ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --extra engine --extra datasets --extra graph --no-default-groups --frozen --no-editable

# Cloud Run's read-only filesystem cannot open a WAL pack, so the script converts the SQLite files
# to rollback-journal mode. The cache is baked in so every cold start hits it. The venv
# interpreter is called directly and not through `uv run`, so nothing can re-resolve the locked
# environment.
ENV RESOLVEKIT_CACHE_DIR=/app/resolvekit-cache
RUN /app/.venv/bin/python scripts/warm_resolvekit_cache.py

# The managed CPython ships pip, which vendors setuptools 70.3.0 with CVE-2025-47273. Nothing at
# runtime installs packages, so pip is removed.
RUN rm -rf /opt/uv-python/*/lib/python3*/site-packages/pip \
    /opt/uv-python/*/lib/python3*/site-packages/pip-*.dist-info

FROM --platform=linux/amd64 debian:bookworm-slim@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e AS runtime

# Every outbound call is HTTPS and needs ca-certificates.
#
# The --only-upgrade packages have fixes the pinned base digest lacks: libpam-* (CVE-2025-6020),
# libzstd1 (CVE-2026-124851), zlib1g (CVE-2026-85091). Drop them once the digest includes the
# fixed versions.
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

# glibc keeps freed heap pages, which the byte ledger (`dfo_apis.datasets.admission.ledger`) does
# not count. Mapping every allocation of 128 KiB or more on its own and trimming the heap top past
# 128 KiB returns that memory after a run of frame builds. MALLOC_ARENA_MAX=2 kept more memory
# than glibc's defaults.
ENV MALLOC_MMAP_THRESHOLD_=131072 \
    MALLOC_TRIM_THRESHOLD_=131072

RUN useradd --create-home --uid 1000 app
USER app

# Baked into the image because `infra` owns the service's environment.
ARG DFO_BUILD_COMMIT=unknown
ENV DFO_BUILD_COMMIT=${DFO_BUILD_COMMIT}

EXPOSE 8080

# exec keeps uvicorn as PID 1, so SIGTERM reaches it for a graceful drain. Cloud Run restarts
# crashed containers, so there is no supervisor.
CMD exec uvicorn --factory dfo_apis.app:create_v2_app --host 0.0.0.0 --port "${PORT}" \
    --log-config /app/log-config.json
