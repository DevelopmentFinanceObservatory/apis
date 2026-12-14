#!/usr/bin/env bash
# Run from the repository root with the test environment active.
set -euo pipefail
base=${1:-origin/v2}
# Branch creation supplies forty zeros. A rewritten branch may lose its
# previous tip. In both cases check the incoming commit against its parent.
if [[ "$base" =~ ^[0-9a-f]{40}$ ]] && ! git cat-file -e "$base^{commit}" 2>/dev/null; then
    base=$(git rev-parse --verify HEAD^1)
fi
if [[ "${2:-}" == --registry-only ]]; then
    exec uv run contract/tools/validate_registry.py --baseline "$base"
fi
for tool in contract/tools/validate_*.py; do
    if [[ "$tool" == contract/tools/validate_registry.py ]]; then
        python "$tool" --baseline "$base"
    else
        python "$tool"
    fi
done
