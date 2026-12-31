"""Two-tower retrieval model and a matrix-factorization baseline.

Both expose encode_users() / encode_items() returning vectors of size
embedding_dim, and score(users, items) = dot product of those vectors, so the
same training/eval code runs against either.

TwoTower L2-normalizes its outputs, so its score is cosine similarity in
[-1, 1] and is meant to be divided by a temperature in the loss. MFBaseline
leaves embeddings raw (classic MF). See DECISIONS.md #2.

history_mode picks how the user tower gets its input vector:
  "id"   -- one learned embedding per user (the original model)
  "mean" / "attn" / "gru" -- built from the user's train history via
            HistoryTower; the MLP after it is the same in every mode.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Tower(nn.Module):
    """id -> embedding -> MLP(embedding_dim -> hidden_dim -> embedding_dim)."""

    def __init__(self, num_ids, embedding_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_ids, embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, ids):
        return self.mlp(self.embedding(ids))


class HistoryTower(nn.Module):
    """user_id -> that user's history items -> one vector -> same MLP as Tower.

    Histories live in two buffers set once by set_history(): `history`
    (num_users, L) of item ids right-padded with 0, and `history_len`
    (num_users,). Variable length is handled by padding + a mask rather than
    packed sequences: every mode indexes the same (B, L) block and either
    masks the padding out (mean, attn) or reads the GRU output at position
    len-1, before the padding starts (gru). Users with an empty history get
    the learned `no_history` vector instead.

    History items use their own embedding table, not the item tower's, so the
    item tower is untouched by this change.
    """

    def __init__(self, num_users, num_items, embedding_dim, hidden_dim, mode, max_history,
                 history_dropout=0.0):
        super().__init__()
        self.mode = mode
        self.history_dropout = history_dropout
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.no_history = nn.Parameter(torch.randn(embedding_dim) * 0.1)
        if mode == "attn":
            self.query = nn.Parameter(torch.randn(embedding_dim) * 0.1)
        elif mode == "gru":
            self.gru = nn.GRU(embedding_dim, embedding_dim, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.register_buffer("history", torch.zeros(num_users, max_history, dtype=torch.long))
        self.register_buffer("history_len", torch.zeros(num_users, dtype=torch.long))

    def set_history(self, hist, lens):
        self.history.copy_(hist)
        self.history_len.copy_(lens)

    def forward(self, user_ids):
        hist = self.history[user_ids]                                  # (B, L)
        lens = self.history_len[user_ids]                              # (B,)
        # History dropout: during training, with probability history_dropout
        # pretend a user has no history for this step, so the loss updates
        # no_history. Without this the fallback never gets a gradient -- every
        # training user has history by construction, so cold inputs only ever
        # appear at test time. Standard dropout idea, applied to the history
        # input as a whole. Eval always uses the real (or genuinely empty) history.
        if self.training and self.history_dropout > 0:
            drop = torch.rand(len(lens), device=lens.device) < self.history_dropout
            lens = lens.masked_fill(drop, 0)                           # everything below keys off lens
        mask = torch.arange(hist.shape[1], device=hist.device) < lens[:, None]  # (B, L) True on real items
        e = self.item_embedding(hist)                                  # (B, L, D)

        if self.mode == "mean":
            v = (e * mask[..., None]).sum(1) / lens.clamp(min=1)[:, None]      # (B, D)
        elif self.mode == "attn":
            # Finite mask value rather than -inf: exp(-1e9) underflows to exactly 0
            # for real rows, and a fully-masked (cold) row gives uniform finite
            # weights instead of NaN -- discarded by the torch.where below anyway.
            logits = (e @ self.query).masked_fill(~mask, -1e9)                 # (B, L)
            w = torch.softmax(logits, dim=1)                                   # (B, L)
            v = (w[..., None] * e).sum(1)                                      # (B, D)
        else:  # gru: history is oldest -> newest, padding after, so out[len-1] is the final real state
            out, _ = self.gru(e)                                               # (B, L, D)
            v = out[torch.arange(len(lens)), (lens - 1).clamp(min=0)]          # (B, D)

        v = torch.where((lens > 0)[:, None], v, self.no_history)             # cold users -> fallback
        return self.mlp(v)


class TwoTower(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim=128, hidden_dim=256,
                 history_mode="id", max_history=50, history_dropout=0.0):
        super().__init__()
        if history_mode == "id":
            self.user_tower = Tower(num_users, embedding_dim, hidden_dim)
        else:
            self.user_tower = HistoryTower(num_users, num_items, embedding_dim, hidden_dim,
                                           history_mode, max_history, history_dropout)
        self.item_tower = Tower(num_items, embedding_dim, hidden_dim)

    def encode_users(self, user_ids):
        return F.normalize(self.user_tower(user_ids), dim=-1)

    def encode_items(self, item_ids):
        return F.normalize(self.item_tower(item_ids), dim=-1)

    def score(self, user_ids, item_ids):
        return (self.encode_users(user_ids) * self.encode_items(item_ids)).sum(-1)


class MFBaseline(nn.Module):
    """Plain matrix factorization: dot product of raw embeddings, no MLP."""

    def __init__(self, num_users, num_items, embedding_dim=128):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)

    def encode_users(self, user_ids):
        return self.user_embedding(user_ids)

    def encode_items(self, item_ids):
        return self.item_embedding(item_ids)

    def score(self, user_ids, item_ids):
        return (self.encode_users(user_ids) * self.encode_items(item_ids)).sum(-1)


def load_checkpoint(path, device="cpu"):
    """Rebuild the model train.py saved: {"state_dict", "args", "n_users", "n_items", "metrics"}."""
    ckpt = torch.load(path, map_location=device)
    a = ckpt["args"]
    if a["model"] == "two_tower":
        model = TwoTower(ckpt["n_users"], ckpt["n_items"],
                         history_mode=a.get("history_mode", "id"), max_history=a.get("max_history", 50))
    else:
        model = MFBaseline(ckpt["n_users"], ckpt["n_items"])
    model = model.to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


if __name__ == "__main__":
    users = torch.tensor([0, 1, 2])
    items = torch.tensor([5, 6, 7])
    # toy histories: user 0 has 3 items, user 1 has 1, user 2 is cold
    hist = torch.zeros(10, 4, dtype=torch.long); hist[0, :3] = torch.tensor([5, 6, 7]); hist[1, 0] = 9
    lens = torch.tensor([3, 1, 0] + [0] * 7)
    models = [TwoTower(10, 20), MFBaseline(10, 20)]
    for mode in ["mean", "attn", "gru"]:
        m = TwoTower(10, 20, history_mode=mode, max_history=4)
        m.user_tower.set_history(hist, lens)
        models.append(m)
    for m in models:
        n_params = sum(p.numel() for p in m.parameters())
        mode = getattr(getattr(m, "user_tower", None), "mode", "id")
        print(f"{m.__class__.__name__}[{mode}]: params={n_params} "
              f"user_vec={tuple(m.encode_users(users).shape)} "
              f"item_vec={tuple(m.encode_items(items).shape)} "
              f"score={tuple(m.score(users, items).shape)} "
              f"user_norms={m.encode_users(users).norm(dim=-1).tolist()}")
