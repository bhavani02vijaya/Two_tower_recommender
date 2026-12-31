"""Recall@k / MRR@k / NDCG@k over the test split, scoring every item for every test user.

Items the user already interacted with in train are masked out of the ranking:
recommending something they've already seen isn't a useful hit.
"""

import torch


@torch.no_grad()
def _per_user(model, train, test, num_users, num_items, k, device):
    """Per-user recall/mrr/ndcg tensors (one entry per test user) plus the user ids."""
    model.eval()
    item_vecs = model.encode_items(torch.arange(num_items, device=device))

    # user -> items in train (to mask) and in test (ground truth)
    seen = torch.zeros(num_users, num_items, dtype=torch.bool, device=device)
    seen[train.user.values, train.item.values] = True
    relevant = torch.zeros(num_users, num_items, dtype=torch.bool, device=device)
    relevant[test.user.values, test.item.values] = True

    users = torch.tensor(test.user.unique(), device=device)
    scores = model.encode_users(users) @ item_vecs.T
    scores[seen[users]] = -torch.inf
    top = scores.topk(k, dim=1).indices                          # (U, k)
    hits = relevant[users].gather(1, top).float()                # 1 where top-k item is relevant

    n_relevant = relevant[users].sum(1).float()
    recall = hits.sum(1) / n_relevant

    ranks = torch.arange(1, k + 1, device=device).float()
    mrr = (hits * (1 / ranks)).max(1).values                     # 1/rank of first hit, 0 if none

    discount = 1 / torch.log2(ranks + 1)
    dcg = (hits * discount).sum(1)
    idcg = torch.stack([discount[: int(min(n, k))].sum() for n in n_relevant])
    ndcg = dcg / idcg
    return users, recall, mrr, ndcg


def _means(recall, mrr, ndcg, k):
    return {f"recall@{k}": recall.mean().item(),
            f"mrr@{k}": mrr.mean().item(),
            f"ndcg@{k}": ndcg.mean().item()}


def evaluate(model, train, test, num_users, num_items, k=10, device="cpu"):
    _, recall, mrr, ndcg = _per_user(model, train, test, num_users, num_items, k, device)
    return _means(recall, mrr, ndcg, k)


def evaluate_by_group(model, train, test, num_users, num_items, k=10, device="cpu"):
    """Same metrics split by whether the test user has any training history.

    Cold users (in test, absent from train) have an untrained embedding, so
    their numbers show what the model does with no signal at all. Returns
    {"cold": {...}, "warm": {...}, "all": {...}}, each with the metrics plus
    "users" = number of users in that group. "all" matches evaluate().
    """
    users, recall, mrr, ndcg = _per_user(model, train, test, num_users, num_items, k, device)
    cold_ids = set(test.user.unique()) - set(train.user.unique())
    cold = torch.tensor([u in cold_ids for u in users.tolist()], device=device)
    out = {}
    for name, mask in [("cold", cold), ("warm", ~cold), ("all", torch.ones_like(cold))]:
        out[name] = {**_means(recall[mask], mrr[mask], ndcg[mask], k), "users": int(mask.sum())}
    return out

