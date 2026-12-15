"""Download an InferenceX snapshot through the public API.

Saves the option catalog, availability listing, OpenAPI schema and the raw
benchmark rows of every display model into data/raw/<snapshot>/.

Usage: python -I scripts/fetch_inferencex.py data/raw/<snapshot>
"""
import gzip
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://inferencex.semianalysis.com"
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)


def get(path, **params):
    url = BASE + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=180) as r:
        body = r.read()
        if r.headers.get("Content-Encoding") == "gzip":
            body = gzip.decompress(body)
    return body


for name, path in (("options", "/api/v1/views/options"),
                   ("availability", "/api/v1/availability"),
                   ("openapi", "/api/openapi.json")):
    (out / f"{name}.json").write_bytes(get(path))

models = json.loads((out / "options.json").read_bytes())["models"]
for m in models:
    slug = re.sub(r"[^a-z0-9]+", "_", m["name"].lower()).strip("_")
    target = out / f"benchmarks_{slug}.json"
    if target.exists():
        continue
    body = get("/api/v1/benchmarks", model=m["name"])
    rows = json.loads(body)
    if not isinstance(rows, list):
        sys.exit(f"{m['name']}: unexpected response {body[:200]!r}")
    target.write_bytes(body)
    print(f"{m['name']:32} {len(rows):6} rows  {target.stat().st_size:9} bytes")
    time.sleep(1)
