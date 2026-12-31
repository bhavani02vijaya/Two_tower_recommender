# Decisions

A running log of the choices made while building this, and why.

## 1. Two separate towers instead of one combined model

**Alternative:** a single network that takes `(user_id, item_id)` and outputs a
score (NeuMF, DeepFM, etc.).

**Choice:** two independent towers — `user_id -> vector`, `item_id -> vector` —
scored by dot product.

**Why:** at serving time the item side doesn't depend on the user, so every
item vector can be computed once offline and dropped into a FAISS index. A
request then costs one user-tower forward pass plus one nearest-neighbour
search — O(1) + O(log N) — instead of running a combined scorer over all N
candidates, which is O(N) forward passes per request. The trade-off is that
the model can't learn user×item feature interactions before the final dot
product, which is why this is a *retrieval* stage, not a ranker.

## 2. L2-normalize tower outputs (cosine) rather than raw dot product

**Alternative:** leave tower outputs raw so the score is a dot product whose
magnitude the model can learn freely.

**Choice:** `F.normalize(..., dim=-1)` inside `TwoTower.encode_users()` and
`encode_items()`. Score is cosine similarity in [-1, 1], and the loss divides
it by a temperature.

**Why:**
- InfoNCE with temperature assumes bounded similarities. With raw dot products
  the model can drive the loss down just by growing vector norms instead of
  learning better directions, and the temperature becomes meaningless because
  the scale is already free. Normalizing makes `tau` the one knob that sets
  how peaked the softmax is.
- It removes a popularity shortcut. Unnormalized item vectors tend to grow
  long for popular items so they score high against everyone; with unit
  vectors the model has to encode popularity in direction, which competes
  with actual user preference. This is the behaviour we want for retrieval.
- FAISS `IndexFlatIP` on unit vectors is exactly cosine search, so the
  serving path matches training with no extra steps.

**Cost:** the model loses one degree of freedom (magnitude), and BPR — which
doesn't need bounded scores — gets slightly less expressive. Accepted for
consistency: both losses see the same score function, so the loss comparison
later is fair.

`MFBaseline` stays raw on purpose. It is the classic dot-product MF baseline;
normalizing it would make it a different model.

## 3. Popularity-weighted negatives with a 0.75 exponent

**Alternative:** uniform random negatives, or raw popularity (`p ∝ count`).

**Choice:** for BPR, sample negatives with `p(item) ∝ count^0.75`, where
`count` is the item's number of training interactions.

**Why:**
- Uniform sampling mostly draws long-tail items the model already scores
  low — an easy pair with near-zero gradient. The informative negatives are
  popular items the user *didn't* pick, because those are what the model is
  tempted to recommend to everyone.
- Raw popularity overshoots: a handful of blockbusters would be the negative
  in most pairs and the tail would almost never be contrasted at all.
- `0.75` is the word2vec compromise between the two. It flattens the head
  and lifts the tail without inventing a new hyperparameter to tune; the
  exponent is a constant in `train.py` if it ever needs to change.

Only BPR uses this. InfoNCE takes its negatives from the batch, which are
implicitly popularity-weighted already (popular items show up in more rows).

## 4. Scale factor on the BPR logit

**Problem:** after decision #2, scores are cosine similarities in [-1, 1].
BPR's loss is `-log sigmoid(s_pos - s_neg)`, and the difference can be at
most 2, so `sigmoid(2) ≈ 0.88` is the most confident the model can ever be
about any pair. Worse, the gradient of `-log sigmoid(x)` is `sigmoid(-x)`,
which at x=2 is still 0.12 — so even a perfectly ordered pair keeps pulling
on the weights, and the loss floor sits at ~0.13 instead of 0. In the smoke
run the loss barely moved (0.683 → 0.666 over two epochs).

**Choice:** `-log sigmoid(BPR_SCALE * (s_pos - s_neg))` with `BPR_SCALE = 5.0`
as a constant in `train.py`. The logit range becomes [-10, 10], which lets
sigmoid saturate on well-separated pairs and concentrates gradient on the
pairs that are actually wrong.

**Why not just un-normalize?** That would re-open #2. The scale is a
one-line change local to BPR, and it's the same idea as InfoNCE's
temperature: a fixed multiplier that maps bounded cosine scores onto a range
where the loss behaves. InfoNCE doesn't need a separate fix because dividing
by `TEMPERATURE = 0.05` already scales its logits by 20.

## 5. Metrics differ from the reference repo — reproducing direction, not values

While reading the reference implementation I noticed its `recall_at_k` is
actually hit rate (1 if *any* relevant item is in the top-k) and its
`ndcg_at_k` assumes IDCG = 1 regardless of how many relevant items the user
has. That's why its README reports NDCG@10 = 0.80 alongside Recall@10 = 0.57:
under standard definitions NDCG@k can't exceed hit rate, and for users with
several relevant items DCG can sum past 1, so the reported number isn't a
valid NDCG.

`eval.py` here uses the standard definitions:
- Recall@k = |top-k ∩ relevant| / |relevant|
- MRR@k = 1 / rank of first relevant item in the top-k (0 if none)
- NDCG@k = DCG@k / IDCG@k, with IDCG computed from min(|relevant|, k)

**Consequence, stated up front before seeing any numbers:** absolute scores
in this project will be lower than the reference README's and are not
directly comparable to them. What I'm setting out to reproduce is the
*direction* of their findings — random split > temporal split (leakage),
BPR > InfoNCE on this dataset, popularity-weighted negatives > uniform —
not the specific values.

## 6. Diagnosed the metric gap against the reference repo

Added `hit_rate_at_k()` (diagnostic only, not the primary metric — now archived
in `scripts/experiments/diagnose_metric_gap.py`) that reproduces the reference
repo's actual `recall_at_k` definition: 1.0 if any relevant item appears in the
top-k, else 0.0. Re-scored the existing temporal/BPR checkpoint (best epoch 2)
under this definition: 0.616, versus the reference's reported 0.567 on their own
metric — matching or exceeding it on identical rankings. Confirms the ~15x gap
between this project's Recall@10 (0.037) and the reference's reported number is
entirely definitional (see #5), not a training or capacity deficit. Also worth
noting: with a median of 35 relevant items per user, the maximum possible
Recall@10 for this test set is ~0.29 (10/35) — a ceiling baked into the metric
before any model does anything.

## 7. InfoNCE temperature sweep — ruled out mistuning, not fixed

Swept InfoNCE temperature (0.05, 0.1, 0.2) on the temporal split to check
whether BPR outperforming InfoNCE was a mistuning artifact. Best Recall@10
stayed flat across all three (0.0131 / 0.0124 / 0.0138), and training loss
stayed near the chance floor (ln 1024 ≈ 6.93) at every temperature. Temperature
reshapes the trajectory (τ=0.05 peaks early and decays, τ=0.2 climbs slowly)
but doesn't fix the underlying lack of gradient signal. Rules out mistuning;
likely cause is in-batch negative pool size (batch=1024) being too small for
InfoNCE to get a useful signal, and/or cold-start users diluting the batch —
not pursued further, since BPR is the practical choice for this dataset
regardless of root cause.

## 8. Weight decay and multi-negative BPR — addressed the wrong 63% of the problem

Added `--weight-decay` and `--num-negatives` (multiple BPR negatives per
positive) to test against the temporal split's known peak-then-decline pattern
(best epoch 2, declining ~40% by epoch 20). Ran weight-decay alone (1e-5),
num-negatives alone (5), and both together, plus an overfitting diagnostic
(per-epoch train-sample Recall@10 alongside test Recall@10, gap tracked
explicitly).

Results: weight decay alone gave the best peak (0.0399 vs. baseline 0.0365) and
the smallest train/test gap at that peak (0.0089), but did not stop the later
decline (still fell to 0.023 by epoch 20). More negatives alone was worse at the
peak (0.0339) but modestly better late (0.025 at epoch 20); it also made the
model learn faster and overfit sooner (warning epochs 3-4 vs. baseline's 2-4).
Combining both was worse than weight decay alone (0.0348), with the largest
end-of-training train/test gap of all four runs.

Conclusion (see #9 for why): this decomposition alone suggested regularization
couldn't fully explain or fix the decline, motivating the warm/cold breakdown
below — turned out 63% of the aggregate decline was structural (cold-start
users), not excess model capacity, which is exactly the part these two knobs
cannot touch.

## 9. Decomposed the temporal decline by warm vs. cold users

Split temporal test users into warm (1125, appear in train) and cold (660, zero
training interactions) and tracked Recall@10 separately per epoch
(`--eval-by-group`). Cold-user recall starts anomalously high (0.041 at epoch 2)
— an untrained user embedding, passed through an early, weakly-differentiated
item tower, happens to land near a generic "popular items" direction — then
collapses (~65% drop, to 0.012-0.017) as the item tower differentiates items by
user taste and that accidental alignment breaks. Warm users show a smaller,
partially-recovering ~20% dip, more consistent with ordinary overfitting to
training-period-specific patterns. Weighting by population share, roughly
two-thirds of the aggregate decline is attributable to cold users.

Conclusion: the aggregate temporal Recall@10 conflates two different phenomena
and is a poor single headline metric. Going forward, warm-user Recall@10 is the
more honest measure of retrieval quality; cold-user performance is a separate,
structural limitation of pure-ID embeddings that regularization cannot fix —
motivating demographic/content features (age, gender, occupation) as the actual
fix for cold users, to be considered alongside the planned sequence-aware (GRU)
user tower.

## 10. Sequence-aware user towers (mean/attn/GRU) — reproducing BiasedUserHistorySynthesis

Replaced the static per-user-ID embedding with a representation built from the
user's actual watch history (most recent 50 train items), inspired by
github.com/lkp411/BiasedUserHistorySynthesis (Mean/Attn/GRU variants on the same
dataset). All three modes share the identical item tower, MLP, loss, and negative
sampling as the existing best config (temporal split, BPR, uniform negatives) so
the comparison isolates only the history-combination method. Cold users (no train
history) route through a separate learned no_history fallback vector.

Verified --history-mode id (no change) is bit-identical to the pre-existing code
via torch.equal on outputs and state_dict key order, before trusting any of the
new modes' results.

Results at best epoch: mean 0.0440 all / 0.0508 warm, attn 0.0512 all / 0.0519
warm, GRU 0.0560 all / 0.0538 warm — vs. the static-ID baseline's 0.0499 all /
0.0427 warm. Every history mode beats the baseline on warm users (+19% to +26%),
and critically, warm-user recall no longer collapses after epoch 2-3 the way the
static-ID model did (DECISIONS #8/#9) — it holds steady through epoch 20. GRU has
the best warm recall, best MRR (0.444), and by far the smallest train/test gap
(0.007 vs. mean's 0.043) of the three, though the mean-vs-GRU gap itself is within
single-seed noise (~2-3 points on a ~5-point noise band) and shouldn't be treated
as conclusively settled.

## 11. Cold-user results across history modes were noise, not signal — verified mechanism

Cold-user Recall@10 varied wildly across the three history modes (mean 0.032,
attn 0.050, GRU 0.060) despite an identical mechanism (all cold users route
through the same no_history fallback). Verified directly rather than assumed:
no_history's L2 norm was IDENTICAL (1.210) across all three trained checkpoints
— proof it received zero gradient during training, since every train-set user has
at least one history item, so the empty-history branch is never exercised in
training, only at test time. All 10 sampled cold users get the exact same top-10
list within each mode.

Root cause of the variance: each mode's no_history vector was a fixed random draw
that happened to map, through that mode's specific trained MLP and item tower, to
a list of movies with a different average popularity rank (GRU: rank ~11 of 3533;
attn: ~21; mean: ~49). Cold-user Recall@10 tracked this popularity rank exactly
and monotonically. An initial hypothesis (cosine similarity between no_history and
the mean item vector predicts this) was tested and found to NOT correlate with
the outcome — noted here so the same dead-end isn't re-tried. The popularity-rank
measurement is what actually explains the variance.

Bonus finding from the same check: history-mode warm-user recommendations are
substantially less popularity-driven (avg top-10 pop rank 72-142) than the
static-ID baseline's warm recommendations (rank 13.7, nearly as generic as its
own cold list) — confirming the history modes are genuinely personalizing for
users with real data, not just learning a better popularity prior.

## 12. History dropout — trains no_history on purpose instead of leaving it random

Since no_history never receives gradient under normal training (#11), added
--history-dropout: during training only, each user's history is treated as empty
with the given probability, forcing that batch through no_history and giving it
a real training signal. Evaluation always uses real (or genuinely empty) history,
unchanged.

Tested on the GRU config at dropout 0.1 and 0.3, compared to no dropout (best
epoch 3: all 0.0560, warm 0.0538, cold 0.0598):

  dropout 0.1: all 0.0570, warm 0.0532, cold 0.0637 (best ep 4)
  dropout 0.3: all 0.0579, warm 0.0539, cold 0.0646 (best ep 5)

Headline improvement is modest (+6.5% to +8% cold Recall@10 at best epoch), but
the real effect is stability, not the peak number: without dropout, cold recall
was a random walk across epochs (dropped as low as 0.027 at epoch 17, since the
frozen no_history vector's fit degrades as the rest of the model keeps changing
underneath it); with dropout it holds steady at 0.058-0.066 for all 20 epochs.
no_history's norm moved from 1.210 (untrained) to ~1.10, converging on a
deliberately-popular list (avg rank 6.5, vs. 10.6 for GRU's lucky random draw)
matching what the original static-ID baseline got by accident (cold Recall@10
0.0623).

Warm-user recall did not measurably regress (0.0538/0.0532/0.0539, within noise)
and actually held up better late in training (dropout runs: 0.051-0.052 at epoch
18-20 vs. no-dropout's decayed 0.042) — the no_history vector is small (128-dim)
and saturates quickly, so most training examples still teach the GRU normally.
Dropout 0.3 also gave the smallest train/test gap of any run in the project
(0.029), suggesting a secondary regularization benefit beyond just training the
fallback vector.

Chose dropout=0.3 as the new default/best config. Net result vs. the original
static-ID uniform-negatives baseline (all 0.0499, warm 0.0427, cold 0.0623):
+16% all, +26% warm, +4% cold, best MRR/NDCG of any run, no post-peak collapse in
either group.

Honest limitation: this does not make cold-user recommendations personalized —
it makes them a reliable, deliberately-learned popularity default instead of an
accidental, unstable one. Genuine cold-start personalization would require side
information (age/gender/occupation), not yet implemented.

## 13. Measured the served latency — the 0.7 ms figure does not hold

A draft résumé bullet claimed "0.7 ms median request latency at 3.5K-item
scale" for `/recommend`. Nothing in the repo had produced that number, so
`scripts/benchmark_latency.py` now measures it: 20 warm-up requests discarded,
then 200 timed `GET /recommend/<user_id>` calls per user type, full HTTP round
trip via `requests` against a running uvicorn server, on an M3 MacBook Air
(8 GB), CPU inference. Output in `logs/benchmark_latency.log`.

Result, current served model (GRU + history dropout 0.3, FAISS `IndexFlatIP`,
3533 items × 128 dims):

    user   median    p95    p99    min    max   (ms)
    warm     1.46   1.60   1.71   1.29   1.83
    cold     1.46   1.57   1.67   1.31   1.79

Two back-to-back runs agreed to ±0.02 ms. Warm and cold are indistinguishable:
the GRU still runs over a (zero-length, all-padding) sequence for cold users
before `torch.where` swaps in the fallback, so the cold path saves nothing.

**Where the time goes** (in-process, same machine): the GRU user tower is
0.56 ms and the FAISS search 0.04 ms; the remaining ~0.85 ms is FastAPI +
uvicorn + the `requests` client. The static-id model's user tower is 0.02 ms,
which is where the earlier ~0.7 ms end-to-end figure came from — it was
measured on that model with `urllib`, before the GRU tower replaced it.

**Verdict on the bullet:** *corrected, not confirmed.* The honest number for
the model actually served is **~1.5 ms median, ~1.7 ms p99, end-to-end over
HTTP at 3.5K items**. The 0.7 ms figure was real but described a model that
is no longer the one deployed. The "3.5K-item scale" half of the claim is
verified by the same run (`index.ntotal = 3533`). If a sub-millisecond number
matters, the static-id checkpoint still serves at roughly that speed — but
with the worse warm-user recall documented in #10.
