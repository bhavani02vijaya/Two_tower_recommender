"""One-off diagnostic (archived). Re-scores the temporal/BPR checkpoint with this
project's Recall@10 and the reference repo's hit-rate definition, side by side, to
show the gap against the reference README is definitional. See DECISIONS.md #5, #6.
No training happens here."""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from data import load, ROOT
from model import TwoTower
from eval import evaluate
from train import EMBEDDING_DIM, HIDDEN_DIM, DEVICE

K = 10
CKPT = f"{ROOT}/artifacts/two_tower_bpr_temporal.pt"  # name from train.py's save path
REFERENCE_RECALL = 0.5667  # reference README, "Two-Tower (BPR)" row


def hit_rate_at_k(topk_items, relevant_items):
    """1.0 if any relevant item is in the user's top-k, else 0.0 -- what the
    reference repo's `recall_at_k` actually computes (hit rate, not set recall)."""
    return 1.0 if any(i in relevant_items for i in topk_items) else 0.0


ckpt = torch.load(CKPT, map_location=DEVICE)
train_df, test_df, n_users, n_items = load("temporal")
model = TwoTower(ckpt["n_users"], ckpt["n_items"], EMBEDDING_DIM, HIDDEN_DIM).to(DEVICE)
model.load_state_dict(ckpt["state_dict"])
model.eval()

# This project's metrics
ours = evaluate(model, train_df, test_df, n_users, n_items, k=K, device=DEVICE)

# Same ranking as evaluate(): score all items, mask train positives, top-k
with torch.no_grad():
    item_vecs = model.encode_items(torch.arange(n_items, device=DEVICE))
    users = torch.tensor(test_df.user.unique(), device=DEVICE)
    scores = model.encode_users(users) @ item_vecs.T
    seen = torch.zeros(n_users, n_items, dtype=torch.bool, device=DEVICE)
    seen[train_df.user.values, train_df.item.values] = True
    scores[seen[users]] = -torch.inf
    top = scores.topk(K, dim=1).indices.cpu().numpy()

relevant = test_df.groupby("user")["item"].agg(set)
hit_rate = sum(hit_rate_at_k(top[i], relevant[u]) for i, u in enumerate(users.tolist())) / len(users)

print(f"checkpoint: {os.path.relpath(CKPT, ROOT)} (best epoch {ckpt['metrics']['epoch']})")
print(f"test users: {len(users)}, median relevant items/user: {relevant.map(len).median():.0f}")
print()
print(f"  Recall@{K}   (this project, set recall)   {ours[f'recall@{K}']:.4f}")
print(f"  Hit-rate@{K} (reference's 'recall_at_k')  {hit_rate:.4f}")
print(f"  Reference README Recall@{K}              {REFERENCE_RECALL:.4f}  (their number, their metric)")
