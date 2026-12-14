#!/usr/bin/env bash
# From the apis root, pass "packages" or a staged spec-kit python directory.
set -euo pipefail
source_dir=${1:?expected packages or a staged python directory}
version=${2:?expected a Python version}
packages=(spec-kit frame-grammar client-contract descriptions provenance-docs dfo-spec-kit-components)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/python"
for package in "${packages[@]}"; do
    mkdir "$work/python/$package"
    for input in README.md pyproject.toml uv.lock src tests; do
        cp -R "$source_dir/$package/$input" "$work/python/$package/"
    done
done
if [[ "$source_dir" == packages ]]; then
    ln -s "$PWD/contract" "$work/contract"
    python3 contract/tools/standalone.py "$work"
else
    mirror=$(cd "$source_dir/.." && pwd)
    ln -s "$mirror/registries" "$work/registries"
    ln -s "$mirror/vectors" "$work/vectors"
fi
unset VIRTUAL_ENV UV_PROJECT_ENVIRONMENT PYTHONPATH
for package in "${packages[@]}"; do
    cd "$work/python/$package"
    uv sync --locked --no-editable --python "$version"
    .venv/bin/python -m pytest -q -o addopts= tests
done
