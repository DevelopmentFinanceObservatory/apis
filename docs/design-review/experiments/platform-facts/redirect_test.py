"""Redirect-chain test for E5 claim 2.

Two local servers on different ports. Chain:
  POST http://127.0.0.1:A/versions?format=csv  -> 303 -> http://127.0.0.1:A/rows   (same origin)
  GET  http://127.0.0.1:A/rows                 -> 302 -> <second hop URL>          (cross host)
  GET  <second hop URL>                        -> 200 (the 'signed URL' with X-Goog-Signature)
Second hop URL variants:
  xhost: http://localhost:B/file   (different hostname, different port)
  xport: http://127.0.0.1:B/file   (same hostname, different port)
Each client sends POST with a JSON body, Authorization: Bearer and a custom header.
Run: /home/user/apis/.venv/bin/python redirect_test.py > results.json
"""
import json, subprocess, sys, threading, shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG = []
PORTS = {}
VARIANT = {"name": "xhost"}


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _go(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        LOG.append({
            "client": CURRENT["client"], "variant": VARIANT["name"],
            "host_hdr": self.headers.get("Host"), "method": self.command,
            "path": self.path,
            "authorization": self.headers.get("Authorization"),
            "x-custom": self.headers.get("X-Custom"),
            "content-type": self.headers.get("Content-Type"),
            "body_len": len(body),
        })
        a, b = PORTS["a"], PORTS["b"]
        if self.path.startswith("/versions"):
            self._r(303, {"Location": f"http://127.0.0.1:{a}/rows"})
        elif self.path.startswith("/rows"):
            host = "localhost" if VARIANT["name"] == "xhost" else "127.0.0.1"
            self._r(302, {"Location": f"http://{host}:{b}/file?X-Goog-Signature=abc&X-Goog-Expires=300"})
        elif self.path.startswith("/file"):
            self._r(200, {"Content-Type": "text/csv"}, b"period,value\n2022,1\n")
        else:
            self._r(404, {})

    do_GET = do_POST = _go

    def _r(self, code, hdrs, body=b""):
        self.send_response(code)
        for k, v in hdrs.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


CURRENT = {"client": ""}


def start(key):
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    PORTS[key] = s.server_address[1]
    threading.Thread(target=s.serve_forever, daemon=True).start()


start("a"); start("b")
A = PORTS["a"]
URL = f"http://127.0.0.1:{A}/versions?format=csv"
HDRS = {"Authorization": "Bearer SECRET", "X-Custom": "yes", "Content-Type": "application/json"}
BODY = '{"x":1}'
RESULT = {}


def run(client, fn):
    CURRENT["client"] = client
    start_i = len(LOG)
    try:
        out = fn()
    except Exception as e:  # noqa
        out = f"ERROR {type(e).__name__}: {e}"
    RESULT.setdefault(VARIANT["name"], {})[client] = {"outcome": out, "requests": LOG[start_i:]}


def curl(*extra, x=True):
    def f():
        cmd = ["curl", "-s", "-S", "--noproxy", "*", "-o", "-", "-w", "\n[final %{http_code} redirects=%{num_redirects}]",
               *(["-X", "POST"] if x else []), "-H", "Authorization: Bearer SECRET", "-H", "X-Custom: yes",
               "-H", "Content-Type: application/json", "-d", BODY, *extra, URL]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return (r.stdout + r.stderr).strip()
    return f


def req():
    import requests
    s = requests.Session(); s.trust_env = False
    r = s.post(URL, data=BODY, headers=HDRS, timeout=10)
    return f"{r.status_code} history={[h.status_code for h in r.history]} final_method={r.request.method}"


def httpx_(follow):
    def f():
        import httpx
        with httpx.Client(trust_env=False, follow_redirects=follow) as c:
            r = c.post(URL, content=BODY, headers=HDRS)
            return f"{r.status_code} history={[h.status_code for h in r.history]} final_method={r.request.method}"
    return f


NODE = r"""
const url=process.argv[1];
(async()=>{try{
const r=await fetch(url,{method:'POST',body:'{"x":1}',headers:{'Authorization':'Bearer SECRET','X-Custom':'yes','Content-Type':'application/json'},redirect:'follow'});
console.log(r.status, 'redirected='+r.redirected, r.url.replace(/:\d+/,':PORT'));}catch(e){console.log('ERROR',e.message,e.cause&&e.cause.message)}})();
"""


def node_fetch():
    r = subprocess.run(["node", "-e", NODE, URL], capture_output=True, text=True, timeout=30,
                       env={"PATH": "/opt/node22/bin:/usr/bin:/bin"})
    return (r.stdout + r.stderr).strip()


for v in ("xhost", "xport"):
    VARIANT["name"] = v
    run("curl -L -d (no -X)", curl("-L", x=False))
    run("curl -L -X POST -d", curl("-L"))
    run("curl -L --post302 --post303", curl("-L", "--post302", "--post303", x=False))
    run("curl -L --json", lambda: subprocess.run(["curl","-s","-S","--noproxy","*","-o","-","-w","\n[final %{http_code} redirects=%{num_redirects}]","-L","--json",BODY,"-H","Authorization: Bearer SECRET",URL],capture_output=True,text=True,timeout=30).stdout.strip())
    run("curl -L -X POST (empty body)", lambda: subprocess.run(["curl","-s","-S","--noproxy","*","-o","-","-w","\n[final %{http_code} redirects=%{num_redirects}]","-L","-X","POST","-H","Authorization: Bearer SECRET",URL],capture_output=True,text=True,timeout=30).stdout.strip())
    run("curl -L --location-trusted -d", curl("-L", "--location-trusted", x=False))
    run("curl (no -L)", curl())
    run("requests", req)
    run("httpx default", httpx_(False))
    run("httpx follow_redirects=True", httpx_(True))
    if shutil.which("node") or True:
        run("node fetch (undici)", node_fetch)

json.dump({"ports": PORTS, "curl": subprocess.run(["curl", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
           "node": subprocess.run(["/opt/node22/bin/node", "--version"], capture_output=True, text=True).stdout.strip(),
           "results": RESULT}, sys.stdout, indent=1)
