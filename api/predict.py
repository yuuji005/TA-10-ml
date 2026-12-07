import json
import math
from http.server import BaseHTTPRequestHandler
from pathlib import Path

M = json.loads((Path(__file__).parent.parent / "model.json").read_text())


def predict(values):
    z = [(v - m) / s for v, m, s in zip(values, M["mean"], M["std"])]
    nearest = sorted((math.dist(z, x), y) for x, y in zip(M["X"], M["y"]))[: M["k"]]
    jinak = sum(y for _, y in nearest)
    return (1 if jinak * 2 > M["k"] else 0), jinak  # K ganjil -> tidak ada seri


class handler(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {k: M[k] for k in ("features", "examples", "range", "k", "accuracy")})

    def do_POST(self):
        try:
            v = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))["values"]
        except Exception:
            return self._send(400, {"error": "body harus JSON {\"values\": [...]}"})
        ok = isinstance(v, list) and len(v) == len(M["features"]) and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0 for x in v
        )
        if not ok:
            return self._send(400, {"error": f"butuh {len(M['features'])} angka >= 0"})
        label, jinak = predict(v)
        self._send(200, {"label": label, "jinak": jinak, "ganas": M["k"] - jinak, "k": M["k"]})
