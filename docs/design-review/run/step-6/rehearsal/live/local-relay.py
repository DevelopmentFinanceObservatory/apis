from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, urlunsplit

HOST = "127.0.0.1"
API = 58090
SITE = 58091
RELAY = 58092
MEDIA_PATH = "/download/storage/v1/b/"
HOP_HEADERS = {
    "connection",
    "content-length",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


class Relay(BaseHTTPRequestHandler):
    def _relay(self) -> None:
        url = urlsplit(self.path)
        if url.scheme or url.netloc:
            self.send_error(404)
            return
        media = url.path.startswith(MEDIA_PATH)
        if media and self.command in {"GET", "HEAD"}:
            upstream = API
        elif url.path.startswith("/v2/") and self.command in {"GET", "HEAD", "POST"}:
            upstream = SITE
        else:
            self.send_error(404)
            return
        forbidden = HOP_HEADERS | {"host"}
        if media:
            forbidden |= {"authorization", "cookie", "x-api-key"}
        headers = {
            key: value for key, value in self.headers.items() if key.lower() not in forbidden
        }
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 <= length <= 65536:
            self.send_error(413)
            return
        body = self.rfile.read(length) if length else None
        connection = HTTPConnection(HOST, upstream, timeout=85)
        try:
            connection.request(self.command, self.path, body, headers)
            answer = connection.getresponse()
            payload = answer.read()
            self.send_response(answer.status)
            for key, value in answer.getheaders():
                field = key.lower()
                if field in HOP_HEADERS or field in {"date", "server"}:
                    continue
                if field == "location":
                    link = urlsplit(value)
                    if (
                        link.scheme == "http"
                        and link.netloc == f"{HOST}:{API}"
                        and link.path.startswith(MEDIA_PATH)
                    ):
                        value = urlunsplit(
                            (link.scheme, f"{HOST}:{RELAY}", link.path, link.query, "")
                        )
                        print(
                            f"Mapped local emulator location to website origin :{RELAY}", flush=True
                        )
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(payload)
        finally:
            connection.close()

    do_GET = _relay
    do_HEAD = _relay
    do_POST = _relay


ThreadingHTTPServer((HOST, RELAY), Relay).serve_forever()
