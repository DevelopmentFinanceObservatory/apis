#!/bin/bash
set -euo pipefail
: "${DFO_REPOS:?Set DFO_REPOS to the absolute path containing the six checkouts}"
[[ "$DFO_REPOS" == /* ]]
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
python3 verify-v2-api.py
test -n "$(command -v node)"
export PATH="$(dirname "$(command -v node)"):$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
python3 - <<'PY'
import socket
for port in (55419, 54449, 55439, 58090, 58091, 58092):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
PY
old="$here/live"
work=$(mktemp -d /private/tmp/dfo-live.XXXXXXXX)
echo "$work"
cd "$work"
mkdir apis site sdk logs logs/v2-crossing
echo "dfo-local-$(basename "$work" | cut -d. -f2 | tr '[:upper:]' '[:lower:]')" > project
git -C "$DFO_REPOS/apis" archive 117e808af56f575baa8b35ee254b7130589e15a4 | tar -xf - -C apis
git -C "$DFO_REPOS/website" archive 34048faa06df42273522ed12850195273aa76266 | tar -xf - -C site
git -C "$DFO_REPOS/sdk" archive de6dbd95184c62ef3d2046c8565ccfbe693a8505 | tar -xf - -C sdk
cp -cR "$DFO_REPOS/website/node_modules" site/
cp -cR "$DFO_REPOS/sdk/typescript/node_modules" sdk/typescript/
ln -s "$DFO_REPOS/sdk/python/.venv" sdk/python/.venv
export PYTHONPATH="$work/sdk/python/src"
sdk/python/.venv/bin/python -c 'from pathlib import Path; import dfo; print(dfo.__file__); assert Path(dfo.__file__).is_relative_to(Path.cwd()/"sdk/python")'
for f in feature-stack.sh run-route457.sh local-relay.py derive-live.py slot-live.py route457-live.py run-site-crossing.sh sdk/v2-site-crossing.py sdk/typescript/v2-site-crossing.ts; do
  sed "s|__WORK__|$work|g" "$old/$f" > "$f"
done
cp "$old/rank-live.py" "$old/fixed-rank.py" .
python3 - <<'PY'
from pathlib import Path
for relative,replacements in {
    'scripts/local-stack/compose.yaml': {'55418': '55419', '54443': '54449'},
    'scripts/local-stack/local.env': {'55418': '55419', '54443': '54449', '58083': '58090'},
    'scripts/local-stack/stack.sh': {'58083': '58090', '54443': '54449'},
}.items():
    path=Path('apis')/relative
    text=path.read_text()
    for old,new in replacements.items():
        assert old in text
        text=text.replace(old,new)
    if relative.endswith('stack.sh'):
        flag='    smoke-v2) smoke_v2 ;;\n'
        assert text.count(flag)==1
        text=text.replace(flag,flag+'    start-v2) start_server /v2 ;;\n    stop-api) stop_server ;;\n')
    path.write_text(text)
PY
trap 'bash feature-stack.sh down >logs/down 2>&1' EXIT
bash feature-stack.sh up >logs/up 2>&1
apis/.venv/bin/python rank-live.py "$work/apis" green-final
apis/.venv/bin/python derive-live.py compare
apis/.venv/bin/python derive-live.py compare background
apis/.venv/bin/python slot-live.py before
bash run-route457.sh
bash feature-stack.sh stop-api
apis/.venv/bin/python slot-live.py change-fixture
bash feature-stack.sh start-v2
apis/.venv/bin/python slot-live.py verify
apis/.venv/bin/python fixed-rank.py
python3 "$here/verify-v2-api.py"
echo "All live checks passed."
