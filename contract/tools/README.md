# Contract tools

Run every command from the apis root. `just contract-test` runs all of these checks as CI does.

## Validators

Each `validate_*.py` checks committed JSON against its schema and against the rules the schema cannot express, which its docstring lists. A validator of a vector suite does not import the package whose vectors it checks, so it cannot accept a vector because the implementation drifted the same way. The package's tests run the implementation.

```bash
uv run contract/tools/validate_registry.py --baseline origin/main
uv run contract/tools/validate_unit_vectors.py
```

`validate_all.sh` runs them all against one baseline. Three compare with a git revision and need `--baseline`: `validate_registry.py`, `validate_invariant_register.py` and `validate_identity_rules.py`. The last one imports the taxonomy model, so run it in the project environment: `uv run python contract/tools/validate_identity_rules.py --baseline <ref>`. The other scripts bring their dependencies with `uv run`.

`validate_registry.py --write-v2` writes the `v2` mappings of `registries/codes.json` from the packaged `/v2` document.

## Mirror

`python contract/tools/mirror.py` stages a temporary copy of the public spec-kit repository and validates it. With a path it stages into that checkout, which must be disposable: it replaces the six package directories, the contract directories and all of `tools/`. Only the client contract's validator is mirrored. Run the others here.

`.github/workflows/contract-mirror.yml` publishes the mirror when an apis release on `main` is published. It is off until all of this is done:

1. In spec-kit, replace the CI calls to the validators and `tools/tests` that the mirror leaves out with the client contract's validator and the standalone package tests. Staging refuses a workflow that references a tool that is gone.
1. Freeze spec-kit `dev` at the commit in `contract/SOURCE`. If `dev` has advanced, import its changes first.
1. Bring that commit into spec-kit `main` and protect the branch. Let the publisher update `main` directly under every active pull request rule.
1. Set the secret `SPEC_KIT_MIRROR_TOKEN` and the variable `DFO_CONTRACT_MIRROR=true`.

If a release has no tag in the mirror, compare `APIS_REVISION` there with the release commit, read the failed run, correct the cause and rerun that release. **Never move a published tag, and never replay an older release over a newer one.**
