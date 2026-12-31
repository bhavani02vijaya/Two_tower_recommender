# two-tower-rec

A two-tower retrieval model on MovieLens-1M, built one decision at a time to
reproduce — and where the data disagreed, diverge from — the reference
implementation at [Nikgauttam/Two-Tower-Retrieval-System](https://github.com/Nikgauttam/Two-Tower-Retrieval-System).
Every non-obvious choice, dead end, and diagnostic is written up in
[DECISIONS.md](DECISIONS.md); this README is the short version.

## Key findings

**1. The reference repo's headline number is a different metric.**
This project's Recall@10 on the temporal split is 0.037. The reference reports
0.567 for the same setup — a ~15x gap. Reading their eval code, their
`recall_at_k` is actually hit rate (1 if *any* relevant item is in the top-10),
and their NDCG assumes one relevant item per user, which is why their README
shows NDCG@10 = 0.80 above Recall@10 = 0.57 — impossible under standard
definitions. Re-scoring this project's checkpoint with *their* definition gives
0.62, i.e. matching or exceeding their number on identical rankings. The gap was
definitional, not a training deficit. Worth knowing before comparing any two
recommender papers' Recall@k. ([#5](DECISIONS.md#5-metrics-differ-from-the-reference-repo--reproducing-direction-not-values),
[#6](DECISIONS.md#6-diagnosed-the-metric-gap-against-the-reference-repo))

**2. The temporal split's "overfitting" is two-thirds cold-start.**
On a chronological 80/20 split, test Recall@10 peaks at epoch 2 and falls ~40%
by epoch 20 while train recall keeps climbing — textbook overfitting, apparently.
Weight decay and extra BPR negatives barely moved it. Splitting test users into
warm (1125, seen in train) and cold (660, zero training interactions) showed
why: cold users' recall starts anomalously *high* (0.041) and collapses ~65%,
while warm users dip ~20% and partially recover. Roughly two-thirds of the
aggregate decline is cold users the model has no information about. Aggregate
Recall@10 on a temporal split is a poor headline metric; warm-user recall is
the honest one. ([#8](DECISIONS.md#8-weight-decay-and-multi-negative-bpr--addressed-the-wrong-63-of-the-problem),
[#9](DECISIONS.md#9-decomposed-the-temporal-decline-by-warm-vs-cold-users))

**3. Building the user vector from watch history fixes the warm-user half,
and history dropout makes the cold-user half deliberate.**
Replacing the per-user id embedding with a GRU over the user's last 50 train
items (mean and attention variants also tested, after
[lkp411/BiasedUserHistorySynthesis](https://github.com/lkp411/BiasedUserHistorySynthesis))
lifts warm-user Recall@10 from 0.043 to 0.054 (+26%) and removes the post-peak
collapse. It does nothing for cold users on its own — the fallback vector they
route through never sees a gradient, because no training user has an empty
history, so cold results across the three variants were pure init luck (verified:
identical untrained norm in all three checkpoints). Training with 30% history
dropout fixes that: the fallback learns a deliberate popularity list and cold
recall holds at 0.058–0.066 every epoch instead of wandering down to 0.027.
Current best: **all 0.058 / warm 0.054 / cold 0.065**, vs the static-id
baseline's 0.050 / 0.043 / 0.062. Cold users are not personalised — they get a
reliable default instead of an accidental one.
([#10](DECISIONS.md#10-sequence-aware-user-towers-meanattngru--reproducing-biaseduserhistorysynthesis),
[#11](DECISIONS.md#11-cold-user-results-across-history-modes-were-noise-not-signal--verified-mechanism),
[#12](DECISIONS.md#12-history-dropout--trains-no_history-on-purpose-instead-of-leaving-it-random))

**You can see findings 2 and 3 directly in the API.** The same two real test
users, served first by the static-id model and then by the current GRU +
history-dropout model:

`GET /recommend/654` — warm user, 35 training interactions:

| rank | static id | score | GRU + history dropout | score |
|---|---|---|---|---|
| 1 | Star Wars: Episode IV - A New Hope (1977) | 0.697 | Star Wars: Episode V - The Empire Strikes Back (1980) | 0.817 |
| 2 | Matrix, The (1999) | 0.669 | Star Wars: Episode IV - A New Hope (1977) | 0.790 |
| 3 | Raiders of the Lost Ark (1981) | 0.667 | Matrix, The (1999) | 0.783 |
| 4 | Terminator 2: Judgment Day (1991) | 0.666 | Terminator 2: Judgment Day (1991) | 0.771 |
| 5 | Star Wars: Episode V - The Empire Strikes Back (1980) | 0.664 | Star Wars: Episode VI - Return of the Jedi (1983) | 0.770 |
| 6 | Star Wars: Episode VI - Return of the Jedi (1983) | 0.650 | Raiders of the Lost Ark (1981) | 0.763 |
| 7 | Jurassic Park (1993) | 0.646 | Princess Bride, The (1987) | 0.737 |
| 8 | Ghostbusters (1984) | 0.638 | E.T. the Extra-Terrestrial (1982) | 0.735 |
| 9 | Men in Black (1997) | 0.638 | Blade Runner (1982) | 0.712 |
| 10 | Godfather, The (1972) | 0.628 | Alien (1979) | 0.711 |

`GET /recommend/1` — cold user, zero training interactions:

| rank | static id | score | GRU + history dropout | score |
|---|---|---|---|---|
| 1 | Star Wars: Episode IV - A New Hope (1977) | 0.778 | American Beauty (1999) | 0.734 |
| 2 | Saving Private Ryan (1998) | 0.774 | Star Wars: Episode IV - A New Hope (1977) | 0.724 |
| 3 | American Beauty (1999) | 0.761 | Silence of the Lambs, The (1991) | 0.699 |
| 4 | Star Wars: Episode VI - Return of the Jedi (1983) | 0.753 | Saving Private Ryan (1998) | 0.692 |
| 5 | Shawshank Redemption, The (1994) | 0.748 | Sixth Sense, The (1999) | 0.684 |
| 6 | L.A. Confidential (1997) | 0.746 | Shawshank Redemption, The (1994) | 0.683 |
| 7 | Terminator 2: Judgment Day (1991) | 0.745 | Star Wars: Episode V - The Empire Strikes Back (1980) | 0.682 |
| 8 | Fargo (1996) | 0.743 | Matrix, The (1999) | 0.676 |
| 9 | Matrix, The (1999) | 0.735 | Godfather, The (1972) | 0.675 |
| 10 | Raiders of the Lost Ark (1981) | 0.734 | Raiders of the Lost Ark (1981) | 0.668 |

Under the static-id model, the cold user's untrained embedding sat near the
initialisation mean, and the item tower had learned that popular items belong
near "the average user" — so the cold list was the all-time top-rated set at
*higher* confidence than the warm user's own list. Confidence measured
proximity to the crowd, not knowledge of the user.

Under the GRU model the picture inverts. The warm user's list is now built from
what they actually watched: it keeps the Star Wars / Matrix / T2 core and swaps
generic hits (Jurassic Park, Ghostbusters, Men in Black, Godfather) for
*Princess Bride*, *E.T.*, *Blade Runner*, *Alien* — 80s sci-fi/adventure, and
at scores of 0.71–0.82. The cold user gets the deliberately-learned fallback:
still the top-rated set (every cold user receives this identical list), but at
0.67–0.73 — now *lower* than the warm user's, as it should be. The model is
finally more confident about someone it knows than someone it doesn't. The
API returns a `"warm": true/false` field so callers can tell the two regimes
apart.

**Also, briefly:** random 80/20 splitting leaks future interactions and inflates
Recall@10 about 2x (0.075 vs 0.037) — reproduced the reference's leakage
finding. BPR beat InfoNCE by ~3x; a temperature sweep (0.05/0.1/0.2) ruled out
mistuning but did not find the cause, so InfoNCE was set aside rather than
fixed. Uniform BPR negatives beat popularity-weighted ones on the temporal split
(0.050 vs 0.037), the opposite of what the reference asserts (they never ran
that ablation). ([#7](DECISIONS.md#7-infonce-temperature-sweep--ruled-out-mistuning-not-fixed))

A ceiling caveat on all the numbers: temporal test users have a median of 35
relevant items (mean 64), so Recall@10 is bounded well below 1 before any model
does anything — 10/35 ≈ 0.29 for the median user, and 0.42 averaged over all
test users (mean of min(10, n_relevant)/n_relevant).

## Results

All runs: MovieLens-1M, ratings ≥ 4 as positives, 20 epochs, Adam 1e-3,
batch 1024, dim 128, one seed. Numbers are the best epoch by test Recall@10
(see Limitations). Per-epoch logs for every row are in [logs/](logs/).

| split | loss | negatives | user tower | Recall@10 | MRR@10 | NDCG@10 | warm R@10 | cold R@10 | best ep |
|---|---|---|---|---|---|---|---|---|---|
| random | BPR | pop^0.75 | id | 0.0748 | 0.247 | 0.120 | — | — | 19 |
| temporal | BPR | pop^0.75 | id | 0.0365 | 0.322 | 0.184 | 0.034 | 0.040 | 2 |
| temporal | InfoNCE τ=0.05 | in-batch | id | 0.0131 | 0.119 | 0.058 | — | — | 4 |
| temporal | BPR | uniform | id | 0.0499 | 0.435 | 0.259 | 0.043 | 0.062 | 3 |
| temporal | BPR | uniform | mean | 0.0440 | 0.325 | 0.194 | 0.051 | 0.032 | 4 |
| temporal | BPR | uniform | attn | 0.0512 | 0.378 | 0.232 | 0.052 | 0.050 | 5 |
| temporal | BPR | uniform | gru | 0.0560 | 0.444 | 0.260 | 0.054 | 0.060 | 3 |
| temporal | BPR | uniform | **gru + history dropout 0.3** | **0.0579** | **0.455** | **0.273** | 0.054 | 0.065 | 5 |

Warm = 1125 test users with training history, cold = 660 without. Weight-decay,
multi-negative, temperature and dropout-0.1 ablations are in DECISIONS #7, #8, #12.

## Architecture

- **Two towers** ([src/model.py](src/model.py)): `Embedding → Linear → ReLU →
  Linear`, one per side, outputs L2-normalised so the score is cosine similarity
  in [-1, 1]. Items are encoded once offline; only the user tower runs at query
  time. An `MFBaseline` (raw embeddings, dot product) shares the same interface.
- **User tower input** (`--history-mode`): `id` looks up one embedding per user;
  `mean` / `attn` / `gru` build the vector from the user's last 50 train items
  (padding + mask, chronological, own item-embedding table so the item tower is
  untouched). Empty histories route through a learned `no_history` vector;
  `--history-dropout` blanks a fraction of training users so that vector is
  actually trained. Everything after this point is identical across modes.
- **Losses** ([src/train.py](src/train.py)): BPR with a fixed logit scale (cosine
  scores are bounded, so the sigmoid needs widening — DECISIONS #4) and
  popularity-weighted (`count^0.75`) or uniform negatives; InfoNCE with in-batch
  negatives and a temperature. Adam, checkpoint on best test Recall@10.
- **Eval** ([src/eval.py](src/eval.py)): standard Recall/MRR/NDCG@10, all items
  scored per test user, train items masked. Optional warm/cold breakdown.
- **Serving**: [scripts/export_index.py](scripts/export_index.py) encodes every
  item into a FAISS `IndexFlatIP` (exact search — 3533 items, no need for IVF)
  and saves the internal-index ↔ MovieLens-id mapping plus titles.
  [api/main.py](api/main.py) loads model, index and mappings once and serves
  top-k with the user's train items filtered out. **1.46 ms median / 1.7 ms
  p99** end-to-end over HTTP (M3 MacBook Air, CPU): 0.56 ms is the GRU user
  tower, 0.04 ms the FAISS search, the rest is FastAPI/uvicorn/client.
  Measured by [scripts/benchmark_latency.py](scripts/benchmark_latency.py),
  200 requests after 20 warm-ups, warm and cold users separately
  ([log](logs/benchmark_latency.log), DECISIONS #13).

## Setup

Python 3.13. Tested on macOS (Apple Silicon, MPS).

```bash
pip install -r requirements.txt
```

**faiss on macOS:** the pip `faiss-cpu` wheel bundles its own OpenMP runtime
and segfaults when torch (which bundles another) is in the same process. On
macOS, replace it with the conda build:

```bash
pip uninstall faiss-cpu && conda install -c pytorch faiss-cpu
```

and keep `import faiss` *before* `import torch` — torch then reuses the
already-loaded runtime. Both serving files do this and say why in a comment;
reordering the imports crashes silently with exit code 139. The pip wheel is
fine on Linux.

Download [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/) and
unzip so that `data/raw/ml-1m/ratings.dat` and `movies.dat` exist. `data/` is
not in the repo.

### Train

```bash
python src/train.py --split random --loss bpr
python src/train.py --split temporal --loss bpr
python src/train.py --split temporal --loss infonce
python src/train.py --split temporal --loss bpr --uniform-negatives
python src/train.py --split temporal --loss bpr --uniform-negatives --history-mode gru --history-dropout 0.3 --eval-by-group   # current best
```

~3–5 s/epoch on MPS for id/mean/attn, ~28 s/epoch for gru; 20 epochs. Each run prints per-epoch test metrics, a
train-sample Recall@10 and the gap, and saves `artifacts/<model>_<loss>_<split>[...].pt`
at the best epoch. Other flags: `--weight-decay`, `--num-negatives`,
`--temperature`, `--model mf`, `--eval-by-group`, `--max-history`. Logs from the runs behind
DECISIONS.md are in [logs/](logs/).

### Export and serve

```bash
python scripts/export_index.py   # defaults to the gru + history-dropout 0.3 checkpoint (current best)
uvicorn api.main:app --port 8000
python scripts/benchmark_latency.py   # against the running server; appends to logs/benchmark_latency.log
```

`artifacts/` (checkpoints, FAISS index, id maps) is gitignored and regenerated
by the commands above.

## API

`GET /health`

```bash
curl localhost:8000/health
```
```json
{"status": "ok", "checkpoint": "artifacts/two_tower_bpr_temporal_uniform_gru_hd0.3.pt", "items": 3533}
```

`GET /recommend/{user_id}` — `user_id` is the original MovieLens id. Optional
`k` (default 10, 1–100).

```bash
curl "localhost:8000/recommend/654?k=3"
```
```json
{
  "user_id": 654,
  "warm": true,
  "recommendations": [
    {"rank": 1, "movieId": 1196, "title": "Star Wars: Episode V - The Empire Strikes Back (1980)", "score": 0.817},
    {"rank": 2, "movieId": 260,  "title": "Star Wars: Episode IV - A New Hope (1977)",             "score": 0.7898},
    {"rank": 3, "movieId": 2571, "title": "Matrix, The (1999)",                                   "score": 0.7835}
  ]
}
```

Unknown ids return a 404 with `{"detail": "user_id 999999 not found"}`;
non-integer ids get FastAPI's standard 422.

## Limitations

- **Best epoch is chosen on the test split.** There is no validation split;
  every "best epoch" number above is optimistic by whatever the epoch-selection
  step buys. The per-epoch logs show the full trajectories so the effect can be
  judged, but a clean comparison would carve a validation window out of train.
- **Single seed.** Differences of ~0.003 Recall@10 (e.g. mean vs attn vs gru on
  warm users, dropout 0.1 vs 0.3) are within run-to-run noise. MPS is also not
  bit-deterministic: rerunning the same command reproduces epoch curves to
  ±0.003, not exactly. The API score tables above are from the checkpoint the
  logged run produced; a regenerated checkpoint gives the same rankings with
  scores that differ by a few hundredths.
- **Training-time history includes the target.** In history modes a user's
  history is all of their train items, so the item being scored in a batch is
  also in the sequence the GRU reads. Test evaluation is clean (test items are
  never in the history, train items are masked from the ranking), but this
  inflates the `train_recall@10` diagnostic for history modes and is not how a
  production sequential model would be trained.
- **Cold users share one list.** The learned fallback is a single vector, so
  every user without training history gets identical recommendations.
- **No automated tests.** `python src/model.py` and `python src/data.py` are
  smoke checks; correctness was verified by hand as documented in DECISIONS.md.

## What's next

The sequence-aware user tower is built (finding 3). What it doesn't do is
personalise cold users — they all receive the same learned default list.
The next step is side information: MovieLens ships age, gender and occupation
for every user, which would give a cold user a *specific* starting vector
instead of a shared one. Also worth doing before trusting the mean-vs-GRU
ordering: a second and third seed, since the gap is within single-run noise.
