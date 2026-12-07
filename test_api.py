# python test_api.py  -> self-check API tanpa Vercel
import json, threading, urllib.request, urllib.error
from http.server import HTTPServer
import pandas as pd
from api.predict import handler, M

srv = HTTPServer(("127.0.0.1", 0), handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_port}/api/predict"

def post(body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Length": str(len(json.dumps(body)))})
    try:
        r = urllib.request.urlopen(req); return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)

df = pd.read_csv("data.csv")
for label in (0, 1):
    row = df[df.diagnosis == label][M["features"]].median().tolist()
    code, d = post({"values": row})
    assert code == 200 and d["label"] == label, (label, d)
assert post({"values": [1, 2]})[0] == 400
assert post({"values": [1, 2, 3, 4, -5]})[0] == 400
assert post({"values": [True] * 5})[0] == 400
assert post({"x": 1})[0] == 400
assert json.load(urllib.request.urlopen(url))["k"] == M["k"]
print("OK")
