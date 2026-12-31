"""Encode every item with the item tower and build an exact FAISS index for serving.

    python scripts/export_index.py [--checkpoint artifacts/xxx.pt]

Writes artifacts/item_index.faiss and artifacts/id_maps.json, then prints a
sanity query for one test user.
"""

import argparse
import os
import sys

import faiss  # must come before torch: both bundle libomp and loading torch's first segfaults faiss
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from data import load, save_id_maps, ROOT
from model import load_checkpoint

INDEX_PATH = f"{ROOT}/artifacts/item_index.faiss"

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", default=f"{ROOT}/artifacts/two_tower_bpr_temporal_uniform_gru_hd0.3.pt")
args = ap.parse_args()

model, ckpt = load_checkpoint(args.checkpoint)
n_items = ckpt["n_items"]

with torch.no_grad():
    item_vecs = model.encode_items(torch.arange(n_items)).numpy().astype("float32")

# Vectors are L2-normalised (DECISIONS #2), so inner product == cosine.
index = faiss.IndexFlatIP(item_vecs.shape[1])
index.add(item_vecs)
faiss.write_index(index, INDEX_PATH)
maps = save_id_maps()

print(f"checkpoint: {os.path.relpath(args.checkpoint, ROOT)}  "
      f"(split={ckpt['args']['split']}, loss={ckpt['args']['loss']}, best epoch {ckpt['metrics']['epoch']})")
print(f"indexed {index.ntotal} items, dim {item_vecs.shape[1]} -> {os.path.relpath(INDEX_PATH, ROOT)}")

# Sanity check: top-5 for the first test user, skipping items they saw in train.
train, test, _, _ = load(ckpt["args"]["split"])
user = int(test.user.iloc[0])
seen = set(train[train.user == user].item)
with torch.no_grad():
    q = model.encode_users(torch.tensor([user])).numpy()
scores, ids = index.search(q, 5 + len(seen))
print(f"\nsample user: internal {user} = MovieLens user_id {maps['users'][user]} "
      f"({len(seen)} train items, {'warm' if seen else 'cold'})")
shown = 0
for score, i in zip(scores[0], ids[0]):
    if i in seen:
        continue
    movie_id = maps["items"][i]
    print(f"  {score:.3f}  {movie_id:5d}  {maps['titles'][movie_id]}")
    shown += 1
    if shown == 5:
        break
