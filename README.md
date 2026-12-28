# DFO data APIs

HTTP APIs that turn a plain-English question about development finance into a precise data definition, build a versioned dataset from it, and serve the result as CSV, Parquet, or Excel files. The service is a Python FastAPI application that runs as one container image.

It is part of the [Development Finance Observatory](https://github.com/DevelopmentFinanceObservatory) (DFO), an initiative of [ONE Data](https://data.one.org) built on [Google Data Commons](https://datacommons.org). The organisation profile lists its repositories.

This repository is under active development. Interfaces, schemas, and data may change without notice.

## Use the API

The public API is served from the DFO website under `/api/v1`. Requests work without an API key. Version 2 of the API is under `/v2`. A deployment serves each group of its routes when the matching `DFO_V2_MOUNT_*` setting is on.

```bash
curl -fsS https://developmentfinance.org/api/v1/search/healthz
```

The [API guide](docs/guide/quickstart.md) walks through a full request: resolve a question, create a dataset, and download the files. [Concepts](docs/guide/concepts.md) explains specs, versions, and the confirmation sentence, and [API conventions](docs/guide/conventions.md) covers URLs, versioning, and errors.

## What's inside

The service mounts these API surfaces on one shared HTTP platform:

- Search API (`/api/search`) resolves a natural-language request with Gemini against a Data Commons graph and returns a structured data specification.
- Datasets API (`/api/datasets`) creates dataset definitions, materialises observation tables to files, and tracks versions.
- Graph API (`/api/graph`) resolves names to graph nodes and describes the data available in the graph.
- Presentation API (`/api/presentation`) assembles dataset frames into component specifications for rendering.
- Skills API (`/api/skills`) serves the published skills catalogue.

Version 2 is a separate FastAPI app in `src/dfo_apis/v2`, mounted on the same platform at `/v2`. Its route groups cover the service and OpenAPI documents, datasets, jobs, search, graph, and components.

Each API surface, along with storage and composition, has a package in `src/`. The `packages/dfo-data-tools` workspace package contains the SDMX client, materialisation pipeline, and shared HTTP platform. Routes, response headers, and configuration variables are in the [reference](docs/reference.md). The package layout is in the [maintainer notes](docs/development.md).

## Getting started

The test suite runs offline against recorded fixtures and works without cloud access. You need Python 3.12 through [uv](https://docs.astral.sh/uv/), the [`just`](https://just.systems) command runner, and Docker. The contract fixtures are in this checkout.

```bash
just setup    # env file, dependencies, pre-commit hooks
just check    # lint, type check, workflow lint, the full test suite, and the package smoke check
```

The `just dev` recipe starts the server, which requires access to Gemini, a Data Commons graph, and two published artefacts: the coverage index and origin catalogue in ONE's Google Cloud project (`dev-fin-observatory`). Without that access, read the code, run the tests, and use the public API above.

With access, set `GEMINI_API_KEY` in `.env`. The search binder defaults to Jev, as in dfo-dev and dfo-prod, so also set `TYPESAFE_API_KEY`, or set `SEARCH_BINDER=gemini` to bind on Gemini alone. Then start the server with hot reload on port 8083 and check it:

```bash
just dev
curl http://localhost:8083/api/search/healthz
```

## Documentation

- [API guide](docs/guide/quickstart.md): quickstart, concepts, and how-tos for the public API.
- [Reference](docs/reference.md): endpoints, platform headers, and configuration.
- [Maintainer notes](docs/development.md): package layout, evaluation harness, CI, containers, and releases.
- [Deployment](deploy/README.md): Cloud Run, migrations, and scheduled jobs.

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

MIT. See [LICENSE](LICENSE).
