# Contributing

Issues and pull requests are welcome. The ONE Data team maintains this repository. For a large change, such as a new contract, a schema change, or a new package, open an issue first so the design can be discussed before you write it.

Please follow the [Code of Conduct](https://github.com/DevelopmentFinanceObservatory/.github/blob/main/CODE_OF_CONDUCT.md). Report security problems through GitHub private vulnerability reporting (the "Report a vulnerability" button under the Security tab, see the [security policy](https://github.com/DevelopmentFinanceObservatory/.github/blob/main/SECURITY.md)), and keep them out of public issues. For questions, see [SUPPORT.md](https://github.com/DevelopmentFinanceObservatory/.github/blob/main/SUPPORT.md).

## Setup and checks

Use [uv](https://docs.astral.sh/uv/) from the apis root. The six distributions in `packages/` share the workspace lock during development. Their own locks serve standalone installations. CI runs each standalone suite on Python 3.12 and 3.13.

```bash
uv sync --frozen --extra engine --extra eval --extra datasets --extra graph
just contract-test
bash contract/tools/test_distributions.sh packages 3.13
```

`just contract-test` runs the validators, the six package suites, and the [validator tests](tools/README.md). Local checks compare the registry with the branch point. To use another baseline, run `CONTRACT_BASE=<commit> just contract-test`. CI compares against the PR base or the previous push tip. For a first push it compares with `origin/main`. Fetch missing commits before retrying.

Edit the canonical file in `contract/registries/` and update its packaged copies in `packages/` together. The validators compare their bytes. See the [registry formats](registries/README.md).

### Dependency age

Each package's `pyproject.toml` and each script under `contract/tools/` set `exclude-newer = "7 days"`, so uv resolves only releases at least 7 days old. This needs uv 0.9.17 or later. A security fix younger than 7 days goes in through `exclude-newer-package` in that package's `[tool.uv]` table, naming the one package. Dependabot's uv reads the same setting, so a Dependabot security update fails until the fix is 7 days old or `exclude-newer-package` names it.

### Workflow lint

A change under `.github/` also needs actionlint and zizmor to pass. CI runs the same two:

```bash
actionlint
uvx --exclude-newer "7 days" zizmor==1.33.1 --offline .github
```

## Branches and commits

During the migration, open contract pull requests against `v2`. CI runs when the draft becomes ready for review and on pushes to `v2` and `dev`. Commit messages follow Conventional Commits.

## What a pull request needs

- A passing `ci` check. It is the check to require on `dev` and `main`, and it passes only when every job in `.github/workflows/ci.yml` passes: lint, tests, validators, the sharded `contract/tools/tests`, and workflow lint. A new push cancels the run on the previous commit, so that commit shows a failed `ci`, which is expected.
- Tests for new behaviour. A change to a contract updates its vectors in the same pull request.
- Updated docs. A change to a package's public behaviour adds an entry under `Unreleased` in that package's `CHANGELOG.md`.
- Compliance with [policies/](policies/README.md), which says which change to which artifact needs which version bump.

Maintainer notes, such as how the packages depend on one another and how releases are checked, are in [docs/development.md](docs/development.md).
