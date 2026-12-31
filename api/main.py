"""Serve top-k recommendations from the exported item index.

    uvicorn api.main:app --port 8000

    GET /health
    GET /recommend/{user_id}?k=10      user_id is the original MovieLens id

Model, index and id maps are loaded once at import time. Items the user already
rated in train are filtered out, same rule as eval.py.
"""

import os
import sys

import faiss  # before torch -- see scripts/export_index.py
import torch
from fastapi import FastAPI, HTTPException, Query

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from data import load, load_id_maps, ROOT
from model import load_checkpoint

CHECKPOINT = os.environ.get("CHECKPOINT", f"{ROOT}/artifacts/two_tower_bpr_temporal_uniform_gru_hd0.3.pt")

model, ckpt = load_checkpoint(CHECKPOINT)
index = faiss.read_index(f"{ROOT}/artifacts/item_index.faiss")
maps = load_id_maps()
user_index = {uid: i for i, uid in enumerate(maps["users"])}  # MovieLens id -> internal
train, _, _, _ = load(ckpt["args"]["split"])
seen = train.groupby("user")["item"].agg(set).to_dict()      # internal user -> train items

app = FastAPI(title="two-tower recommender")


@app.get("/health")
def health():
    return {"status": "ok", "checkpoint": os.path.relpath(CHECKPOINT, ROOT), "items": index.ntotal}


@app.get("/recommend/{user_id}")
def recommend(user_id: int, k: int = Query(10, ge=1, le=100)):
    if user_id not in user_index:
        raise HTTPException(404, f"user_id {user_id} not found")
    u = user_index[user_id]
    skip = seen.get(u, set())
    with torch.no_grad():
        q = model.encode_users(torch.tensor([u])).numpy()
    scores, ids = index.search(q, min(k + len(skip), index.ntotal))
    recs = []
    for score, i in zip(scores[0], ids[0]):
        if i in skip:
            continue
        movie_id = maps["items"][i]
        recs.append({"rank": len(recs) + 1, "movieId": movie_id,
                     "title": maps["titles"][movie_id], "score": round(float(score), 4)})
        if len(recs) == k:
            break
    return {"user_id": user_id, "warm": bool(skip), "recommendations": recs}
