#!/usr/bin/env bash
# Install the dfo-data-tools workspace member on its own, the way external consumers
# (`ai`) do: as a commit-pinned git dependency with a subdirectory, into fresh virtual
# environments that share nothing with the project's .venv. Then check what the bare
# install carries and leaves out, and that the sdmx extra imports on its own.
#
# Usage: scripts/smoke_package_install.sh, also run as `just smoke` and by ci.yml's
# package-install job.
#
# It installs the commit at HEAD, so uncommitted changes are outside the check, and the
# script warns when the tree has any. The commit is named explicitly because a CI
# checkout is a detached HEAD, which has no default branch for a bare git+file:// URL to
# fall back to. The environments live in a temporary directory, removed on exit. The
# script calls each environment's interpreter directly, since `uv run` at the workspace
# root would sync the root project's lockfile into the environment and undo the
# standalone install.
set -euo pipefail

root="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
cd "$root"

commit="$(git rev-parse HEAD)"
echo "Installing dfo-data-tools from commit $commit"
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "::warning::the working tree has uncommitted changes. This check installs commit $commit and ignores them"
fi

scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
# A file URI percent-encodes the checkout path, so a `#`, `@` or space in it cannot end
# the path early or be read as the URL's fragment or revision.
root_uri="$(python3 -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).as_uri())' "$root")"
source_url="git+$root_uri@$commit#subdirectory=packages/dfo-data-tools"
# A git-subdirectory install names the workspace dependencies at the same commit.
contract_sources=(
    "dfo-spec-kit @ git+$root_uri@$commit#subdirectory=packages/spec-kit"
    "dfo-spec-kit-components @ git+$root_uri@$commit#subdirectory=packages/dfo-spec-kit-components"
    "dfo-spec-kit-descriptions @ git+$root_uri@$commit#subdirectory=packages/descriptions"
    "dfo-spec-kit-frame-grammar @ git+$root_uri@$commit#subdirectory=packages/frame-grammar"
    "dfo-spec-kit-provenance-docs @ git+$root_uri@$commit#subdirectory=packages/provenance-docs"
)


bare="$scratch/bare"
uv venv --quiet "$bare"
uv pip install --quiet --python "$bare/bin/python" "dfo-data-tools @ $source_url" "${contract_sources[@]}"

# The bare install carries no surface, formats, sdmx, generation or storage dependency.
installed="$(uv pip list --python "$bare/bin/python")"
offenders=""
checked=0
for pkg in fastapi uvicorn starlette openpyxl httpx google-auth resolvekit numpy cloud-sql-python-connector pg8000 google-cloud-storage; do
    checked=$((checked + 1))
    if grep -qi "^${pkg} " <<< "$installed"; then
        offenders="$offenders $pkg"
    fi
done
if [ "$checked" -eq 0 ]; then
    echo "::error::the disallowed-package check covered no packages"
    exit 1
fi
if [ -n "$offenders" ]; then
    echo "::error::Standalone dfo-data-tools install pulled in disallowed packages:$offenders"
    exit 1
fi
echo "ok: the bare install carries none of $checked disallowed packages"

# `dfo_data_tools.assembler` (jsonschema plus the frame grammar, both core dependencies) is the one
# module presentation_api and presentation_store need from this package that a bare
# install carries. The platform's contract modules (problem bodies, codes, validation,
# roles, trace ids) load without FastAPI. materialise and datacommons.sdmx need the sdmx
# extra (httpx, pyarrow).
pure_modules=(
    dfo_data_tools.assembler.catalogue
    dfo_data_tools.platform.wire.codes
    dfo_data_tools.platform.wire.diagnostics
    dfo_data_tools.platform.wire.health
    dfo_data_tools.platform.wire.problem
    dfo_data_tools.platform.wire.validation
    dfo_data_tools.platform.vocabulary.roles
    dfo_data_tools.platform.telemetry.trace
    dfo_spec_kit.registry
)
"$bare/bin/python" -c "import importlib, sys
for name in sys.argv[1:]:
    importlib.import_module(name)
print(f'ok: the {len(sys.argv) - 1} pure imports load')" "${pure_modules[@]}"

absent_without() {
    local module="$1" extra="$2"
    if "$bare/bin/python" -c "import $module" 2>/dev/null; then
        echo "::error::import $module succeeded without the $extra extra installed."
        exit 1
    fi
    echo "ok: $module is absent without the $extra extra"
}
absent_without dfo_data_tools.platform.web.app surface
absent_without dfo_data_tools.materialise.run.pipeline sdmx
absent_without dfo_data_tools.datacommons.sdmx.client sdmx
absent_without dfo_data_tools.materialise.output.formats formats

# The sdmx extra alone is what sdmx-live.yml installs, so it gets a positive import
# check in an environment of its own.
sdmx="$scratch/sdmx"
uv venv --quiet "$sdmx"
uv pip install --quiet --python "$sdmx/bin/python" "dfo-data-tools[sdmx] @ $source_url" "${contract_sources[@]}"
"$sdmx/bin/python" -c "import dfo_data_tools.materialise.run.pipeline; import dfo_data_tools.datacommons.sdmx.client; import dfo_data_tools.datacommons.graph.client; print('ok: materialise, datacommons.sdmx and datacommons.graph import under the sdmx extra')"
