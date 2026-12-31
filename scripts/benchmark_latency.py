"""Measure end-to-end /recommend latency against a running API server.

    uvicorn api.main:app --port 8000      # in another terminal
    python scripts/benchmark_latency.py [--url http://localhost:8000] [--n 200]

Times the full HTTP round trip with `requests` (not the model call in-process),
separately for a warm user (has train history) and a cold user (routed through
the no_history fallback). 20 warm-up requests per user are discarded first.
Appends the report to logs/benchmark_latency.log.
"""

import argparse
import os
import platform
import subprocess
import sys
import time
from datetime import datetime

import faiss  # before torch -- see scripts/export_index.py
import requests

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from data import load, load_id_maps, ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--n", type=int, default=200, help="timed requests per user type")
ap.add_argument("--warmup", type=int, default=20)
args = ap.parse_args()

health = requests.get(f"{args.url}/health", timeout=5).json()
index = faiss.read_index(f"{ROOT}/artifacts/item_index.faiss")
maps = load_id_maps()

# First test user with history and first without, by original MovieLens id.
train, test, _, _ = load("temporal")
train_users = set(train.user)
warm = next(u for u in sorted(test.user.unique()) if u in train_users)
cold = next(u for u in sorted(test.user.unique()) if u not in train_users)
users = {"warm": maps["users"][warm], "cold": maps["users"][cold]}


def time_requests(user_id, n):
    url = f"{args.url}/recommend/{user_id}"
    ms = []
    for _ in range(n):
        t0 = time.perf_counter()
        r = requests.get(url)
        ms.append((time.perf_counter() - t0) * 1000)
        r.raise_for_status()
    return sorted(ms)


def pct(xs, p):
    return xs[min(len(xs) - 1, round(p / 100 * (len(xs) - 1)))]


chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() \
    if platform.system() == "Darwin" else platform.processor()

lines = [
    f"benchmark {datetime.now():%Y-%m-%d %H:%M}  {platform.system()} {chip}  python {platform.python_version()}",
    f"server {args.url}  checkpoint {health['checkpoint']}",
    f"index: {index.ntotal} items, dim {index.d}, IndexFlatIP (exact)",
    f"{args.warmup} warm-up + {args.n} timed GET /recommend/<user_id> per user type, full HTTP round trip via requests",
    "",
    f"{'user':5s} {'id':>5s} {'median':>8s} {'p95':>8s} {'p99':>8s} {'min':>8s} {'max':>8s}   (ms)",
]
for kind, uid in users.items():
    time_requests(uid, args.warmup)
    ms = time_requests(uid, args.n)
    lines.append(f"{kind:5s} {uid:5d} {pct(ms, 50):8.2f} {pct(ms, 95):8.2f} {pct(ms, 99):8.2f} {ms[0]:8.2f} {ms[-1]:8.2f}")

out = "\n".join(lines)
print(out)
with open(f"{ROOT}/logs/benchmark_latency.log", "a") as f:
    f.write(out + "\n\n")
