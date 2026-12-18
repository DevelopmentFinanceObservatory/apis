"""Check the coordinated DFO v2-api revisions. Optional fixture checks use the local test checkouts."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PINS = {
    "website": "34048faa06df42273522ed12850195273aa76266",
    "ai": "7481fb1d4ccc97fd674c001efa052d221aaf8ed4",
    "sdk": "de6dbd95184c62ef3d2046c8565ccfbe693a8505",
    "analytics": "294be6e6f4549aa38401e604fa403ece599ce818",
    "infra": "ef5ceccd996f40676a386a9aed0b66084c6ccb80",
    "apis": "117e808af56f575baa8b35ee254b7130589e15a4",
}
ROOT = Path(os.environ.get("DFO_REPOS", ".")).resolve()
CHECKOUTS = {name: ROOT / name for name in PINS}

PRODUCER = "c9c71c310ca9ed3f932d0baca1777931515f31d8"


def capture(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def remote_heads():
    fields = [
        f'{repo}:repository(owner:"DevelopmentFinanceObservatory",name:"{repo}")'
        '{ref(qualifiedName:"refs/heads/v2-api"){target{oid}}}'
        for repo in PINS
    ]
    response = json.loads(
        capture("gh", "api", "graphql", "-f", "query=query{" + " ".join(fields) + "}")
    )
    if response.get("errors") or set(response.get("data") or {}) != set(PINS):
        raise SystemExit("Incomplete response from GitHub")
    return {
        repo: (((data or {}).get("ref") or {}).get("target") or {}).get("oid")
        for repo, data in response["data"].items()
    }


def check_remote():
    heads = remote_heads()
    failed = []
    for repo, expected in PINS.items():
        current = heads.get(repo)
        print(f"{repo:<10} {current or 'missing'}", flush=True)
        if current != expected:
            failed.append(f"{repo} expected {expected}")
    if failed:
        raise SystemExit("Test branch drift detected\n" + "\n".join(failed))


def fixtures():
    api = Path(CHECKOUTS["apis"])
    args = [str(api / ".venv/bin/python"), "-m", "scripts.check_consumer_fixtures"]
    for repo in ["apis", "website", "sdk", "ai"]:
        path = Path(CHECKOUTS[repo])
        if capture("git", "rev-parse", "HEAD", cwd=path) != PINS[repo]:
            raise SystemExit(f"Wrong revision in {path}")
        if capture("git", "status", "--porcelain", cwd=path):
            raise SystemExit(f"Local changes in {path}")
        if repo != "apis":
            args.extend(
                ["--" + repo, str(path), PINS[repo], "--check-producer", f"{repo}={PRODUCER}"]
            )
    with tempfile.TemporaryDirectory() as cache:
        env = dict(os.environ, RESOLVEKIT_CACHE_DIR=cache, PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(args, cwd=api, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixtures", action="store_true", help="Also reproduce the four fixture sets"
    )
    options = parser.parse_args()
    check_remote()
    if options.fixtures:
        fixtures()
        check_remote()
    print("All six v2-api branches match the recorded revisions.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
