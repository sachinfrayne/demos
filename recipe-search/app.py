"""The page: one text box. Run it with `uv run recipes.py serve`, then open http://localhost:8090."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import config
import search


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, value):
        self.reply(status, "application/json", json.dumps(value).encode())

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            self.reply(200, "text/html; charset=utf-8", (config.HERE / "page.html").read_bytes())
        elif path == "/count":
            try:
                self.send_json(200, search.client().count(config.RECIPES).count)
            except Exception as error:
                self.send_json(503, {"error": search.trouble(error) or str(error)})
        else:
            self.reply(404, "text/plain", b"Not found")

    def do_POST(self):
        try:
            asked = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 10_000)))
            parts = [p for p in search.PARTS if p in asked.get("parts", search.PARTS)]
            self.send_json(200, search.search(str(asked["question"]), parts, asked.get("removed", [])))
        except Exception as error:
            self.send_json(503 if search.trouble(error) else 500, {"error": search.trouble(error) or f"{type(error).__name__}: {error}"})

    def log_message(self, *_):
        pass


def run():
    search.search("warm up")  # load the models before the first question
    print(f"Open http://localhost:{config.PORT}  (Ctrl+C stops it)", flush=True)
    try:
        ThreadingHTTPServer(("127.0.0.1", config.PORT), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
