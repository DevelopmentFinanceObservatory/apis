# DFO spec kit

The spec kit has the data contracts that services of the [Development Finance Observatory](https://github.com/DevelopmentFinanceObservatory) share: JSON schemas, registries, conformance vectors, and the Python packages that implement them. Services that must agree on the same bytes, ids and document formats import them from here. They are `apis`, `ai`, `website` and `docs`.

The observatory is an initiative of [ONE Data](https://data.one.org) built on [Google Data Commons](https://datacommons.org). The contracts are under active development and may change without notice.

Every contract has conformance vectors, language-neutral fixtures that an implementation in any language can run against. **Where prose and vectors disagree, the vectors win.**

## Packages

The distributions are in `../packages/`. Each has its version, dependencies, tests and README. All need Python 3.12 or later.

| Distribution                   | Import name               | What it does                                                                                       |
| ------------------------------ | ------------------------- | -------------------------------------------------------------------------------------------------- |
| `dfo-spec-kit`                 | `dfo_spec_kit`            | Reduces a dataset request to a canonical form and its `spec_id`. Reads typed units and registries. |
| `dfo-spec-kit-frame-grammar`   | `dfo_frame_grammar`       | Canonical bytes and `content_version` of a table of observations.                                  |
| `dfo-spec-kit-components`      | `dfo_spec_kit_components` | Schemas and fixtures of cards and charts, and the grammar of the intents that create them.         |
| `dfo-spec-kit-provenance-docs` | `dfo_provenance_docs`     | Decodes and parses the Markdown documents of a Provenance node.                                    |
| `dfo-spec-kit-descriptions`    | `dfo_descriptions`        | Schemas and rules for step records and descriptions.                                               |
| `dfo-spec-kit-client-contract` | `dfo_client_contract`     | What the DFO clients are built to: refusal actions, error codes, saved formats and shared rules.   |

`dfo-spec-kit-frame-grammar` depends on `dfo-spec-kit`, and `dfo-spec-kit-components` on `dfo-spec-kit-descriptions`.

## Install

No package is on PyPI. Install from git, and pin every package to the same apis commit, `dfo-analysis-engine` and `dfo-data-tools` included. uv cannot lock a project that mixes spec-kit and apis URLs for one dependency.

```bash
uv add "git+https://github.com/DevelopmentFinanceObservatory/apis.git@<rev>#subdirectory=packages/spec-kit"
```

The directories are `spec-kit`, `frame-grammar`, `dfo-spec-kit-components`, `provenance-docs`, `descriptions` and `client-contract`. A package that depends on another names it without a URL, so with pip name both at the same commit:

```bash
pip install \
  "dfo-spec-kit-components @ git+https://github.com/DevelopmentFinanceObservatory/apis.git@<rev>#subdirectory=packages/dfo-spec-kit-components" \
  "dfo-spec-kit-descriptions @ git+https://github.com/DevelopmentFinanceObservatory/apis.git@<rev>#subdirectory=packages/descriptions"
```

In a uv project, give each one an entry in `[tool.uv.sources]` at the same `rev`:

```toml
[tool.uv.sources]
dfo-spec-kit-components = { git = "https://github.com/DevelopmentFinanceObservatory/apis.git", rev = "<rev>", subdirectory = "packages/dfo-spec-kit-components" }
dfo-spec-kit-descriptions = { git = "https://github.com/DevelopmentFinanceObservatory/apis.git", rev = "<rev>", subdirectory = "packages/descriptions" }
```

Installing and testing need no access to ONE's Google Cloud project.

## Documentation

- [docs/identity-v1.md](docs/identity-v1.md): what the bindings of a spec identity denote.
- [docs/frame-grammar-v1.md](docs/frame-grammar-v1.md): the frame byte grammar and `content_version`.
- [v2/](v2/README.md): the contract of the `/v2` API.
- [registries/](registries/README.md): the codes, units and other shared lists.
- [policies/](policies/README.md): which change to which artifact needs which version bump.
- [tools/](tools/README.md): the validators and the public mirror.
- [docs/development.md](docs/development.md): maintainer notes.

Issues and pull requests are welcome. See [CONTRIBUTING.md](../CONTRIBUTING.md). The licence is MIT ([LICENSE](LICENSE)).
