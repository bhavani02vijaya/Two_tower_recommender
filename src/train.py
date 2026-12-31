"""Train TwoTower (or MFBaseline) with BPR or InfoNCE, evaluate every epoch,
keep the checkpoint with the best Recall@10.

    python src/train.py --split random --loss bpr
    python src/train.py --split temporal --loss infonce --model mf
    python src/train.py --split temporal --loss bpr --uniform-negatives
    python src/train.py --split temporal --loss bpr --weight-decay 1e-5   # Adam L2 penalty
    python src/train.py --split temporal --loss bpr --num-negatives 5     # BPR negatives per positive
    python src/train.py --split temporal --loss bpr --eval-by-group       # per-epoch warm/cold recall table
    python src/train.py --split temporal --loss bpr --history-mode gru    # user vector from train history (mean|attn|gru)

Every epoch also prints Recall@10 on a fixed sample of train users and the
train-test gap, so overfitting is visible without a separate run.
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from data import load, user_histories, ROOT
from model import TwoTower, MFBaseline
from eval import evaluate, evaluate_by_group

EPOCHS = 20
BATCH_SIZE = 1024
LR = 1e-3
EMBEDDING_DIM = 128
HIDDEN_DIM = 256
TEMPERATURE = 0.05   # InfoNCE only; default for --temperature
BPR_SCALE = 5.0      # BPR only: scores are cosine in [-1, 1], so widen the logit (DECISIONS #4)
POP_EXPONENT = 0.75  # BPR negative sampling: p(item) ∝ count^0.75
SEED = 42

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def bpr_loss(model, users, pos, neg):
    """-log sigmoid(scale * (s(u, pos) - s(u, neg))). Pushes each positive above its sampled negatives.

    Shapes, with B = batch size, K = negatives per positive, D = embedding dim:
        users, pos : (B,)      neg : (B, K)
        u          : (B, D)    p   : (B, D)      n : (B, K, D)
        s_pos      : (B,)   -> unsqueezed to (B, 1) so it broadcasts against
        s_neg      : (B, K)    (dot product of u against each of its K negatives)
        diff       : (B, K)    one pairwise (pos, neg_k) comparison per entry
    Each of the B*K pairs is an ordinary BPR pair; the loss is their mean, so
    K=1 reduces exactly to the single-negative version.
    """
    u = model.encode_users(users)
    s_pos = (u * model.encode_items(pos)).sum(-1, keepdim=True)          # (B, 1)
    s_neg = (u.unsqueeze(1) * model.encode_items(neg)).sum(-1)           # (B, K)
    return -F.logsigmoid(BPR_SCALE * (s_pos - s_neg)).mean()


def infonce_loss(model, users, pos, temperature):
    """Softmax over the batch: every other row's positive is this row's negative."""
    logits = model.encode_users(users) @ model.encode_items(pos).T / temperature
    return F.cross_entropy(logits, torch.arange(len(users), device=users.device))


def train(args):
    torch.manual_seed(SEED); np.random.seed(SEED)
    train_df, test_df, n_users, n_items = load(args.split)

    if args.model == "two_tower":
        model = TwoTower(n_users, n_items, EMBEDDING_DIM, HIDDEN_DIM,
                         args.history_mode, args.max_history, args.history_dropout)
        if args.history_mode != "id":
            model.user_tower.set_history(*user_histories(train_df, n_users, args.max_history))
    else:
        model = MFBaseline(n_users, n_items, EMBEDDING_DIM)
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=args.weight_decay)

    users = torch.tensor(train_df.user.values, device=DEVICE)
    items = torch.tensor(train_df.item.values, device=DEVICE)

    # Negative distribution for BPR: popularity-weighted (word2vec-style
    # smoothing) by default, or flat with --uniform-negatives.
    # Note: a sampled negative may occasionally be a true positive for that
    # user; with ~2% density that's rare enough to ignore.
    if args.uniform_negatives:
        pop = torch.ones(n_items, device=DEVICE) / n_items
    else:
        pop = torch.bincount(items, minlength=n_items).float() ** POP_EXPONENT
        pop = pop / pop.sum()

    os.makedirs(f"{ROOT}/artifacts", exist_ok=True)
    name = f"{args.model}_{args.loss}_{args.split}" + ("_uniform" if args.uniform_negatives else "")
    if args.loss == "infonce" and args.temperature != TEMPERATURE:
        name += f"_t{args.temperature}"
    if args.weight_decay != 0.0:
        name += f"_wd{args.weight_decay}"
    if args.num_negatives != 1:
        name += f"_neg{args.num_negatives}"
    if args.model == "two_tower" and args.history_mode != "id":
        name += f"_{args.history_mode}"
        if args.history_dropout > 0:
            name += f"_hd{args.history_dropout}"
    ckpt_path = f"{ROOT}/artifacts/{name}.pt"
    best = {"recall@10": -1}

    # Overfitting diagnostic: Recall@10 on a fixed sample of train users, treating
    # their train interactions as the relevant set with nothing masked. Sampled
    # once so every epoch is measured on the same users.
    rng = np.random.default_rng(SEED)
    sample_users = rng.choice(train_df.user.unique(), size=test_df.user.nunique(), replace=False)
    train_sample = train_df[train_df.user.isin(sample_users)]
    nothing = train_df.iloc[:0]
    epoch_states = []  # with --eval-by-group: every epoch's weights, for the warm/cold table below

    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(users), device=DEVICE)
        total = 0.0
        for i in range(0, len(perm), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            u, p = users[idx], items[idx]
            if args.loss == "bpr":
                n = torch.multinomial(pop, len(idx) * args.num_negatives, replacement=True)
                loss = bpr_loss(model, u, p, n.view(len(idx), args.num_negatives))
            else:
                loss = infonce_loss(model, u, p, args.temperature)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)

        metrics = evaluate(model, train_df, test_df, n_users, n_items, device=DEVICE)
        train_recall = evaluate(model, nothing, train_sample, n_users, n_items, device=DEVICE)["recall@10"]
        print(f"epoch {epoch:2d}  loss {total / len(users):.4f}  "
              + "  ".join(f"{k} {v:.4f}" for k, v in metrics.items())
              + f"  train_recall@10 {train_recall:.4f}  gap {train_recall - metrics['recall@10']:.4f}"
              + f"  ({time.time() - t0:.0f}s)")
        if args.eval_by_group:
            epoch_states.append({k: v.detach().clone() for k, v in model.state_dict().items()})

        if metrics["recall@10"] > best["recall@10"]:
            best = {**metrics, "epoch": epoch}
            torch.save({"state_dict": model.state_dict(), "args": vars(args),
                        "n_users": n_users, "n_items": n_items, "metrics": best}, ckpt_path)

    print(f"best epoch {best['epoch']}: " + "  ".join(f"{k} {v:.4f}" for k, v in best.items() if k != "epoch"))
    print(f"saved {os.path.relpath(ckpt_path, ROOT)}")

    # Warm vs cold test users, re-scored at every epoch. Cold = no training
    # interactions, so their embeddings were never updated. (DECISIONS #9)
    if args.eval_by_group:
        print("\nrecall@10 by test-user group per epoch")
        for i, state in enumerate(epoch_states, 1):
            model.load_state_dict(state)
            g = evaluate_by_group(model, train_df, test_df, n_users, n_items, device=DEVICE)
            if i == 1:
                print(f"warm users {g['warm']['users']}  cold users {g['cold']['users']}")
                print("epoch   warm    cold    all")
            print(f"{i:5d}  {g['warm']['recall@10']:.4f}  {g['cold']['recall@10']:.4f}  {g['all']['recall@10']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["random", "temporal"], default="random")
    ap.add_argument("--loss", choices=["bpr", "infonce"], default="bpr")
    ap.add_argument("--model", choices=["two_tower", "mf"], default="two_tower")
    ap.add_argument("--uniform-negatives", action="store_true", help="BPR: uniform instead of popularity-weighted negatives")
    ap.add_argument("--temperature", type=float, default=TEMPERATURE, help="InfoNCE temperature")
    ap.add_argument("--weight-decay", type=float, default=0.0, help="Adam L2 weight decay")
    ap.add_argument("--num-negatives", type=int, default=1, help="BPR: negatives sampled per positive")
    ap.add_argument("--eval-by-group", action="store_true", help="after training, print per-epoch warm/cold Recall@10")
    ap.add_argument("--history-mode", choices=["id", "mean", "attn", "gru"], default="id", help="how the user tower builds its input vector")
    ap.add_argument("--max-history", type=int, default=50, help="most recent train items kept per user (history modes only)")
    ap.add_argument("--history-dropout", type=float, default=0.0, help="history modes: P(treat a training user as cold for one step)")
    train(ap.parse_args())
