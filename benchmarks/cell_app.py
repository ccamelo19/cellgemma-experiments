"""Loopback-only prediction UI. Run with python -B cell_app.py."""
import json
import secrets
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from predict_cell import EXAMPLE, ROOT, predict, save, render

HERE = Path(__file__).resolve().parent
RESULT = Path.home() / "CellGemma-prediction.json"
KEY = secrets.token_urlsafe(24)
lock = threading.Lock()
status = {"busy": False, "message": "Ready"}


def update(message):
    status["message"] = message


def run(options):
    try:
        result = predict(ROOT, options["index"], options["treatment"], options["limit"],
                         options.get("profile"), update)
        save(result, RESULT)
        render(result, Path.home() / "CellGemma-Prediction.html")
        update("Prediction saved")
    except Exception as exc:
        update(f"Run failed. Previous output retained. {exc}")
    finally:
        status["busy"] = False
        lock.release()


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, kind="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != self.server.address:
            return self.send_error(403)
        if self.path == "/":
            html = (HERE / "cell_app.html").read_text()
            self.reply(html.replace("API_KEY", KEY).replace("EXAMPLE_TEXT", EXAMPLE).encode(), "text/html")
        elif self.path == "/status":
            self.reply(json.dumps(status).encode())
        elif self.path == "/result":
            self.reply(RESULT.read_bytes() if RESULT.exists() else b"null")
        else:
            self.send_error(404)

    def do_POST(self):
        if (self.path != "/predict" or self.headers.get("Host") != self.server.address
                or self.headers.get("X-Session") != KEY):
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4_000_000:
                return self.send_error(413)
            options = json.loads(self.rfile.read(length))
        except ValueError:
            return self.send_error(400)
        if not lock.acquire(blocking=False):
            return self.send_error(409)
        status.update(busy=True, message="Loading checkpoint")
        threading.Thread(target=run, args=(options,), daemon=True).start()
        self.reply(b"true", code=202)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.address = "127.0.0.1:" + str(server.server_port)
        url = "http://" + server.address
        print("Open", url, "and keep this terminal open. Ctrl+C stops the app.", flush=True)
        webbrowser.open(url)
        server.serve_forever()
