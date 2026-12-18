#!/bin/bash
set -euo pipefail
: "${DFO_REPOS:?Set DFO_REPOS to the absolute path containing the six checkouts}"
[[ "$DFO_REPOS" == /* ]]
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
python3 verify-v2-api.py
test "$(git -C "$DFO_REPOS/ai" rev-parse HEAD)" = "7481fb1d4ccc97fd674c001efa052d221aaf8ed4"
test -z "$(git -C "$DFO_REPOS/ai" status --porcelain)"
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
sed 's/DFO_V2_MOUNT_DATASETS=1 /DFO_V2_MOUNT_COMPONENTS=1 DFO_V2_COMPONENT_WRITES=1 DFO_V2_MOUNT_DATASETS=1 /' feature-stack.sh > feature-write.sh
python3 - <<'PY'
from pathlib import Path
p=Path("apis/scripts/local-stack/local_app.py")
s=p.read_text()
a="            datasets_deps=datasets.cell,\n"
assert s.count(a)==1
p.write_text(s.replace(a,a+'            component_writes=os.environ.get("DFO_V2_COMPONENT_WRITES") == "1",\n'))
PY
python3 - <<'PY'
import json,copy
from pathlib import Path
p=Path("apis/scripts/local-stack/fixtures/readings.json")
d=json.loads(p.read_text())
r,=[r for r in d["readings"] if r["name"]=="oda_germany_to_kenya_ghana_nigeria"]
assert len(r["series"])==3
for code,country,value in [("ETH","Ethiopia",240000000),("UGA","Uganda",200000000),("TZA","Tanzania",170000000)]:
    dcid="country/"+code
    d["places"][dcid]=country
    r["scope"]["entities"]["financingRecipient"].append(dcid)
    synthetic=copy.deepcopy(r["series"][0])
    synthetic["entities"]["financingRecipient"]=dcid
    synthetic["points"]=[["2023",value]]
    r["series"].append(synthetic)
for series in r["series"]:
    series["points"]=[x for x in series["points"] if x[0]=="2023"]
    assert len(series["points"])==1
p.write_text(json.dumps(d,indent=1)+"\n")
PY
bash feature-write.sh up > logs/up-five 2>&1
apis/.venv/bin/python slot-live.py before > logs/before-five 2>&1
python3 - <<'PY'
import socket
from pathlib import Path
for port in (55439,58091,58093):
 with socket.socket() as sock: sock.bind(("127.0.0.1",port))
s=Path("run-route457.sh").read_text()
import json
seeded=json.loads(Path("apis/runs/local-stack/seeded.json").read_text())
spec,=[entry["spec_id"] for entry in seeded if entry["name"]=="oda_germany_to_kenya_ghana_nigeria"]
s=s.replace("spec_7f535e528a2a527aa54b316d4eccbb6e",spec)
s=s[:s.index('    "$work/apis/.venv/bin/python" "$work/route457-live.py"')]
s=s.replace('for mode in notice retirement;', 'for mode in retirement;').replace("NEXT_TELEMETRY_DISABLED=1","MCP_API_TOKEN=\"$DFO_REHEARSAL_TOKEN\" STUDIO_API_BASE=http://127.0.0.1:58093 NEXT_TELEMETRY_DISABLED=1")
s=s.replace("-site-db\"", "-mcp-db\"").replace("route457-site-", "mcp-site-")
Path('run-mcp-web.sh').write_text(s+'    curl -fsS http://127.0.0.1:58091/v2/datasets/'+spec+' >/dev/null\n    DFO_SITE_ORIGIN=http://127.0.0.1:58091 env -u PYTHONPATH PRESENTATION_PUBLIC_URL=http://127.0.0.1:58091/mcp/presentation V2_PRESENTATION_ENABLED=true V2_COMPONENTS_ENABLED=true V2_GRAPH_ENABLED=true LOCAL_SKILLS_ENABLED=true DFO_APIS_URL=http://127.0.0.1:58090 DFO_CALLER_PRINCIPAL=local-caller-principal "$DFO_REPOS/ai/.venv/bin/python" "$here/live/mcp-website.py"\ndone\n')
PY
export here
bash -n run-mcp-web.sh
export DFO_REHEARSAL_TOKEN=$(openssl rand -hex 32)
bash run-mcp-web.sh >logs/web-mcp-five 2>&1 || { tail -12 logs/web-mcp-five|sed -E 's#https?://[^ ]+#URL#g' |cut -c1-150; exit 1; }
grep -E '^(observed|[a-z_]+ (ok|failed))' logs/web-mcp-five|cut -c1-140
python3 "$here/verify-v2-api.py"
echo "MCP fixed top-five test passed."
