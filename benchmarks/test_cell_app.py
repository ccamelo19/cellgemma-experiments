import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cell_app


class LocalRequest:
    def __init__(self, payload):
        self.payload = payload
        self.response = b""

    def makefile(self, *args):
        return io.BytesIO(self.payload)

    def sendall(self, data):
        self.response += data


class AppTests(unittest.TestCase):
    def request(self, method, path, body=b"", key=""):
        header = (f"{method} {path} HTTP/1.1\r\nHost: localhost\r\n"
                  f"Content-Length: {len(body)}\r\nX-Session: {key}\r\n\r\n")
        connection = LocalRequest(header.encode() + body)
        with patch.object(cell_app.Handler, "log_message"):
            cell_app.Handler(connection, ("127.0.0.1", 1), SimpleNamespace(address="localhost"))
        return connection.response

    def test_form_and_status(self):
        self.assertIn(cell_app.KEY.encode(), self.request("GET", "/"))
        self.assertIn(b'"busy": false', self.request("GET", "/status"))

    def test_session_required(self):
        self.assertIn(b"403", self.request("POST", "/predict", b"{}"))

    def test_submit(self):
        body = json.dumps({"index": 0, "limit": 12, "treatment": "example"}).encode()
        with patch.object(cell_app, "predict", side_effect=ValueError("fixture")) as predictor:
            with patch.dict(cell_app.status):
                self.assertIn(b"202", self.request("POST", "/predict", body, cell_app.KEY))
                self.assertTrue(cell_app.lock.acquire(timeout=5))
                cell_app.lock.release()
                self.assertIn("fixture", cell_app.status["message"])
                predictor.assert_called_once_with(cell_app.ROOT, 0, "example", 12, None, cell_app.update)
