#!/usr/bin/env bash
# Run from the repository root with the test environment active.
set -euo pipefail
python contract/tools/check_package_data.py
python contract/tools/served_openapi.py --check
python contract/tools/mirror.py
python contract/v2/policy.py --check
python contract/v2/gen_identity_schemas.py --check
python contract/v2/gen_tool_schemas.py --check
# validate_mock.py and replay_journeys.py check the mock against the strict document.
python contract/v2/strict.py --check
python contract/v2/test_trial_conformance.py
python contract/v2/replay_journeys.py
python contract/v2/validate_mock.py
