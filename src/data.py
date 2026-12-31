"""MovieLens-1M loading and train/test splitting.

Ratings >= 4 are treated as positive implicit feedback; everything else is dropped.
Raw user/item ids are re-indexed to 0..N-1 so they can be used directly as
embedding-table indices.

SPLIT controls how train/test is made:
  "random"   -- sklearn train_test_split, 80/20, seeded. Leaks future
                interactions into train, so metrics will look inflated.
  "temporal" -- sort by timestamp, first 80% train, last 20% test. What a
                real deployment would see.
"""

import json
import os

import pandas as pd
import torch
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RATINGS_PATH = os.path.join(ROOT, "data/raw/ml-1m/ratings.dat")
MOVIES_PATH = os.path.join(ROOT, "data/raw/ml-1m/movies.dat")
ID_MAPS_PATH = os.path.join(ROOT, "artifacts/id_maps.json")
SPLIT = "random"  # "random" or "temporal"
TEST_RATIO = 0.2
SEED = 42


def _read_ratings(path=RATINGS_PATH, min_rating=4):
    df = pd.read_csv(path, sep="::", engine="python",
                     names=["user_id", "item_id", "rating", "timestamp"])
    return df[df["rating"] >= min_rating].reset_index(drop=True)


def load_ratings(path=RATINGS_PATH, min_rating=4):
    df = _read_ratings(path, min_rating)

    # Re-index ids to contiguous ints. Done on the full (filtered) data so
    # train and test share the same index space. Categories are sorted, so
    # internal index i is the i-th smallest original id -- see save_id_maps().
    df["user"] = df["user_id"].astype("category").cat.codes.astype("int64")
    df["item"] = df["item_id"].astype("category").cat.codes.astype("int64")
    return df[["user", "item", "timestamp"]]


def save_id_maps(path=ID_MAPS_PATH):
    """Write internal index -> original id lookups (plus movie titles) for serving.

    "users"[i] / "items"[i] are the original MovieLens ids for internal index i,
    derived from the same sorted categoricals load_ratings() uses. "titles" maps
    movieId -> title for every indexed item.
    """
    df = _read_ratings()
    users = df["user_id"].astype("category").cat.categories.tolist()
    items = df["item_id"].astype("category").cat.categories.tolist()
    movies = pd.read_csv(MOVIES_PATH, sep="::", engine="python", encoding="latin-1",
                         names=["movieId", "title", "genres"])
    titles = dict(zip(movies["movieId"], movies["title"]))
    maps = {"users": users, "items": items, "titles": {m: titles[m] for m in items}}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(maps, f)
    return maps


def load_id_maps(path=ID_MAPS_PATH):
    with open(path) as f:
        maps = json.load(f)
    maps["titles"] = {int(k): v for k, v in maps["titles"].items()}  # json keys are strings
    return maps


def user_histories(train, num_users, max_history=50):
    """Each user's TRAIN items in chronological order, right-padded to max_history.

    Returns (hist, lens): hist is (num_users, max_history) long, lens is
    (num_users,). Only the most recent max_history items are kept. Users with no
    train interactions get lens == 0 and an all-padding row (pad value 0 -- the
    model masks by lens, so the pad value itself is never read). Built from the
    train split only so the test period can't leak into the representation.
    """
    hist = torch.zeros(num_users, max_history, dtype=torch.long)
    lens = torch.zeros(num_users, dtype=torch.long)
    for user, items in train.sort_values("timestamp").groupby("user")["item"]:
        items = items.values[-max_history:]
        hist[user, :len(items)] = torch.tensor(items)
        lens[user] = len(items)
    return hist, lens


def split(df, how=SPLIT, test_ratio=TEST_RATIO):
    if how == "random":
        return train_test_split(df, test_size=test_ratio, random_state=SEED)
    if how == "temporal":
        df = df.sort_values("timestamp")
        cut = int(len(df) * (1 - test_ratio))
        return df.iloc[:cut], df.iloc[cut:]
    raise ValueError(f"unknown split: {how}")


def load(how=SPLIT):
    """Returns (train, test, num_users, num_items)."""
    df = load_ratings()
    train, test = split(df, how)
    return train, test, df["user"].max() + 1, df["item"].max() + 1


if __name__ == "__main__":
    for how in ["random", "temporal"]:
        train, test, n_users, n_items = load(how)
        print(f"[{how}] users={n_users} items={n_items} "
              f"train={len(train)} test={len(test)}")
        print(f"  train timestamp range: {train.timestamp.min()} .. {train.timestamp.max()}")
        print(f"  test  timestamp range: {test.timestamp.min()} .. {test.timestamp.max()}")
        # how many test users / items never appear in train (cold-start)
        print(f"  test users unseen in train: {len(set(test.user) - set(train.user))}")
        print(f"  test items unseen in train: {len(set(test.item) - set(train.item))}")
