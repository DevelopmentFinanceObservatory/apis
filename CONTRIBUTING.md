# Contributing

Issues and pull requests are welcome. The ONE Data team maintains this repository. For a large change, open an issue to discuss it before you write it.

Please follow the [Code of Conduct](https://github.com/DevelopmentFinanceObservatory/.github/blob/main/CODE_OF_CONDUCT.md). Report security problems through the repository's private vulnerability reporting (the "Report a vulnerability" button under the Security tab), as described in the [security policy](https://github.com/DevelopmentFinanceObservatory/.github/blob/main/SECURITY.md). For questions, see [SUPPORT.md](https://github.com/DevelopmentFinanceObservatory/.github/blob/main/SUPPORT.md).

## Set up

You need Python 3.12 through [uv](https://docs.astral.sh/uv/), the [`just`](https://just.systems) command runner, and Docker for the actionlint workflow check. Tests run offline against recorded fixtures. `just check` uses a network connection to pull the actionlint image, fetch zizmor, and install the package for the smoke check.

```bash
just setup    # env file, dependencies, pre-commit hooks
just check    # lint, type check, workflow lint, the full test suite, and the package install smoke check
```

`just` lists every recipe. `just setup` asks for a Gemini key and looks for one in ONE's Secret Manager. Press enter to skip it. The tests do not use the key.

Running the server (`just dev`) needs Gemini and ONE's Data Commons graph, so it is not part of the contributor workflow.

## Before you open a pull request

1. Branch off `dev`, the default branch. Name the branch `api/<feature>` for work on an API surface and `feat/<feature>` otherwise.
1. Run `just check`. It runs the same lint, type check, workflow lint, tests, and package install check CI does, so a green run locally predicts a green run in CI.
1. Run `just format` to apply lint fixes and formatting. The pre-commit hooks installed by `just setup` also check Markdown, spelling, YAML, and workflow files.
1. Open the pull request into `dev`.

A pull request needs passing CI, tests for new behaviour, and updated docs where behaviour or configuration changed. Keep a pull request to one change.

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org): `feat:`, `fix:`, `chore:`, and so on.

## Comments and documentation

The default is to write none. Names, types and tests say what the code does, and prose that repeats them goes out of date.

**Write** what a reader cannot get from the code: why it is done this way when another way looks better, an invariant a change could break, a limit and its reason, a trap in an upstream service, or what a caller must handle.

**Leave out** the steps the code takes, who calls it, how another module works, measurements, build ids, dates and history. A figure stays only when it is the reason for a limit.

- A docstring is one line where possible and ten at most. A function whose name and signature are clear has none.
- A decision is written once: beside the code when it concerns one module, and under "Decisions" in the package's README when it concerns more. Give the reason in a sentence or two, and do not repeat it elsewhere.
- A new document needs a reader and a moment they would open it: a package README, the API guide, or a runbook for an operation that will happen again. Delete the runbook of a one-off operation once it has run everywhere.
- The API's behaviour is stated in `contract/v2/openapi.yaml` and its tests. Do not restate it in prose.

**Some text is behaviour, so change it as you would code**: prompts, `Field` descriptions, the docstrings of pydantic models, enums and typed dicts, the module docstrings a script prints as its help, and everything in `contract/`. The origin catalogue and graph release jobs hash their source files, so an edit to a comment in those modules starts a full build.

## Add a package or route

- Register a new top-level package under `src/` in the root `pyproject.toml`, or it does not reach the image ([steps](docs/development.md#registering-a-new-package)).
- Put a new route in `src/dfo_apis/v2/` and in `contract/v2/openapi.yaml` ([steps](docs/development.md#adding-a-route)).
- Put eval cases in `corpus/<source>.yaml`, one file per source, as [corpus/README.md](corpus/README.md) describes, and run `just corpus-check`.

An eval gate also scores pull requests into `main` that change what the engine reads. On a pull request into `dev`, a maintainer adds the `run-eval` label to run it. It needs repository secrets, so it does not run on pull requests from forks.

## Change the contract

`contract/` and the six spec-kit packages in `packages/` are what other services build on. Open an issue before a new contract, a schema change or a new package.

- Run `just contract-test`. It compares the registries with the branch point. Set `CONTRACT_BASE=<commit>` for another baseline.
- Update the vectors in the same pull request as the contract they test.
- Edit a registry in `contract/registries/` and its packaged copy in `packages/` together, since the validators compare their bytes.
- Follow [contract/policies/](contract/policies/README.md), which says which change needs which version bump.
- Add an entry under `Unreleased` in the package's `CHANGELOG.md` when its public behaviour changes.

CI also tests each package alone on Python 3.12 and 3.13. Run `bash contract/tools/test_distributions.sh packages 3.13` to do the same.

## Maintainer notes

[docs/development.md](docs/development.md) covers the code layout, the evaluation, CI and releases, and [deploy/README.md](deploy/README.md) covers deployment.
