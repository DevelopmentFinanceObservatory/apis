#!/usr/bin/env bash
# Run from the repository root with the test environment active.
set -euo pipefail

# Local branches can lag their upstream. Compare only through the fork point.
# CI supplies the actual PR base or the previous tip, even on a cache hit.
base=${1:-${CONTRACT_BASE:-}}
if [[ -z "$base" ]]; then
    if [[ -n "${GITHUB_ACTIONS:-}" ]]; then
        echo 'Missing CI baseline. Supply the previous revision in CONTRACT_BASE.' >&2
        exit 1
    fi
    targets=()
    for ref in origin/v2 origin/dev origin/main; do
        if git rev-parse --verify --quiet "$ref^{commit}" >/dev/null; then
            targets+=("$ref")
        fi
    done
    if [[ ${#targets[@]} == 0 ]] || ! base=$(git merge-base HEAD "${targets[@]}"); then
        echo 'No local merge base. Fetch the target or supply CONTRACT_BASE.' >&2
        exit 1
    fi
elif [[ "$base" =~ ^0{40}$ ]]; then
    # A branch creation has no previous tip. Preserve all published codes.
    base=origin/main
fi
if ! git rev-parse --verify --quiet "$base^{commit}" >/dev/null; then
    echo "Missing baseline $base. Fetch the commit or supply CONTRACT_BASE for a local check." >&2
    exit 1
fi

if [[ "${2:-}" == --registry-only ]]; then
    uv run contract/tools/validate_invariant_register.py --baseline "$base"
    # The identity rules check reads the taxonomy model, so it runs in the project environment.
    uv run --frozen --no-default-groups python contract/tools/validate_identity_rules.py --baseline "$base"
    exec uv run contract/tools/validate_registry.py --baseline "$base" --check-history
fi
status=0
for tool in contract/tools/validate_*.py; do
    if [[ "$tool" == contract/tools/validate_registry.py ]]; then
        python "$tool" --baseline "$base" --check-history || status=1
    elif [[ "$tool" == contract/tools/validate_invariant_register.py ||
        "$tool" == contract/tools/validate_identity_rules.py ]]; then
        python "$tool" --baseline "$base" || status=1
    else
        python "$tool" || status=1
    fi
done
exit "$status"
