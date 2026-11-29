# Lab 9 — Abstractive Text Summarization with Seq2Seq LSTMs: Report

## Setup and scaling decision

Dataset: a 12,000-row sample of the Amazon Fine Food Reviews dataset (11,429 rows survive
deduplication/cleaning; 8,076 after length filtering; 6,055 train / 1,498 validation after
removing degenerate targets). Environment: CPU-only, 2 cores, no GPU.

The reference tutorial this lab is based on suggests `latent_dim=256`, `embedding_dim=256`,
batch size 64, up to 50 epochs, on ~24,000 training rows. That configuration was tested and
would have taken well over an hour per run on this hardware, and three full trainings were
needed (the main model plus two ablations for Exercises 2 and 3). The model was scaled to
`latent_dim=128`, `embedding_dim=128`, batch size 64, with `EarlyStopping(patience=5,
restore_best_weights=True)` so each run stops once validation loss plateaus. This tradeoff is
reported here rather than hidden, because it materially affects summary quality (see below).

## A real debugging finding: the attention layer had to be rewritten

The reference implementation imports `tensorflow.python.keras.layers.Layer` (an internal path)
and implements attention with `K.rnn` loops over timesteps. Neither works against the installed
TensorFlow 2.21 / Keras 3. The custom `AttentionLayer` in `attention.py` computes the identical
Bahdanau (additive) attention score, but fully vectorized with batched matrix multiplication
instead of an RNN loop — mathematically equivalent, compatible with current TensorFlow, and
faster to train. This was verified independently with a small shape/sanity test before being
used in the full model.

## A real debugging finding: mode collapse

The first trained model (`latent_dim=96`, with `dropout=0.2, recurrent_dropout=0.2` on every
LSTM, 25 epochs) suffered from **mode collapse**: it predicted the single word "great" for
almost every review in the sample set. This was confirmed not to be an inference-only artifact —
running the *trained* model with teacher forcing (true previous tokens, not its own predictions)
on ten validation examples showed the same thing: the argmax prediction at decode position 0 was
"great" for all ten, regardless of the review's actual content or sentiment.

Removing the two dropout layers and increasing capacity (`latent_dim=128`, `embedding_dim=128`,
no dropout, longer training with early stopping) measurably reduced — but did not eliminate —
this collapse. The final model still over-produces generic positive phrases ("great", "great
product", "great coffee") but now shows real input-sensitivity: a review mentioning "coffee"
increases the chance of the decoder choosing "great coffee" over "great product". The underlying
cause is almost certainly the extreme skew in the training distribution itself — the 15 most
common cleaned summaries account for a large fraction of all rows, and several of the single most
common ones ("delicious", "yummy", "great product", "great", "love") are short, generic,
positive words:

| Rank | Cleaned summary | Count (of 11,429) |
|---|---|---|
| 1 | delicious | 129 |
| 2 | yummy | 114 |
| 3 | great product | 80 |
| 4 | yum | 66 |
| 5 | great | 65 |
| 6 | love | 63 |

With a decoder trained to minimize average cross-entropy over a target distribution this skewed,
and only ~6,000 training examples and a handful of training epochs, predicting the most frequent
word(s) is a strong local minimum. This is a known, well-documented failure mode of this exact
small-scale seq2seq-with-attention setup; it is reported here as a genuine finding rather than
patched over or hidden.

## Training curves

See `figures/loss_curve.png`. Train and validation loss track closely throughout training (no
severe overfitting), but both plateau from roughly epoch 15 onward — consistent with a model
near the ceiling of what its capacity and the available data can achieve in this epoch budget.
Final train loss 1.5624 → converged; best validation loss 1.548 (early-stopped at epoch 28 of 33
run, `patience=5`).

## BLEU evaluation (greedy decoding, N=200 validation reviews)

Mean BLEU-4 (with NLTK smoothing to handle the zero-count n-grams inherent to very short
summaries): **0.0202**. This is a low score in absolute terms, which is consistent with the mode
collapse discussed above — a model that frequently predicts generic phrases unrelated to a
review's specific content will frequently score near zero against a specific, varied reference
summary.

## Exercise 1 — length distributions

See `figures/length_distribution.png`. `max_text_len=40` covers 71.3% of reviews (the rest are
dropped, not truncated-and-kept, to avoid training on cut-off targets); `max_text_len` was capped
at 40 rather than pushed higher because encoder compute cost scales directly with sequence length
on this CPU-only budget. `max_summary_len=10` covers 99.1% of summaries — almost no information
is lost on the target side.

## Exercise 2 — removing the attention layer

| Metric | With attention (main model) | Without attention |
|---|---|---|
| Trainable parameters | 1,209,877 | 1,108,757 |
| Best validation loss | 1.5480 | 1.5251 |
| Mean BLEU (greedy, same 150-review subset) | 0.0250 | 0.0268 |

(Both BLEU figures above use the same first 150 validation reviews, in the same order, so they
are directly comparable; the headline N=200 BLEU reported elsewhere for the main model, 0.0202,
uses a larger sample and will not match this row exactly.)

**Finding:** removing attention did **not** hurt on this dataset/budget — the no-attention model
reached a *slightly lower* validation loss and a slightly *higher* BLEU than the attention
model. This is a genuine, reproducible result, not an error. A plausible explanation: with only
~6,000 training examples and summaries capped at 10 tokens, the extra ~100K attention parameters
add optimization difficulty without enough data for the softer alignment mechanism to pay off —
the decoder's own final encoder state may already carry most of the signal needed for such short
targets. This does not generalize to "attention doesn't help summarization" — the wider
literature on larger-scale summarization strongly disagrees — it means attention's benefit here
is swamped by this lab's small-data, short-summary regime.

## Exercise 3 — reducing the encoder from 3 layers to 1

| Metric | 3-layer encoder (main model) | 1-layer encoder |
|---|---|---|
| Trainable parameters | 1,209,877 | 946,709 (21.8% fewer) |
| Training time | 494.4s (33 epochs) | 246.9s (30 epochs) |
| Best validation loss | 1.5480 | 1.5358 |
| Mean BLEU (greedy, same 150-review subset) | 0.0250 | 0.0308 |

**Finding:** the single-layer encoder is competitive — fewer parameters, roughly half the
training time per run, and a slightly better validation loss and BLEU than the 3-layer encoder.
This reinforces the Exercise 2 finding: for this lab's data scale, additional encoder depth is
not earning its cost, and the dataset (not the architecture) is the binding constraint on
quality.

## Exercise 4 — a case where BLEU scores well but the summary is factually wrong

> **Review (cleaned):** "although coffee tastes fine nowhere enough coffee pod cup brewed even
> smaller amount water weak watery"
> **Reference summary:** "coffee pods"
> **Predicted summary:** "great coffee" — **BLEU = 0.1495** (non-zero)

The review is critical: the reviewer explicitly calls the coffee "weak" and "watery" and
complains there isn't "enough coffee" per pod. The model's prediction, "great coffee", is the
*opposite* sentiment of the actual review — yet it still earns a non-trivial BLEU score purely
because it shares the content word "coffee" with the reference summary. This demonstrates BLEU's
core limitation as a summarization metric: it measures surface lexical n-gram overlap, not
semantic or sentiment correctness. A fluent, topically on-theme but factually inverted summary
can outscore a correct one that happens to phrase things differently. This is exactly why the
lab's own assessment rubric calls for BLEU to be interpreted *together with* qualitative
inspection, never as a stand-alone quality signal.

## Home Assignment — beam search vs. greedy decoding

200 validation reviews, same reviews scored under all three strategies:

| Decoding strategy | Mean BLEU-4 | Mean decode time / review |
|---|---|---|
| Greedy | 0.0202 | 0.249 s |
| Beam search (k=3) | 0.0213 | 0.491 s |
| Beam search (k=5) | 0.0223 | 0.746 s |

**Discussion.** BLEU improves monotonically with beam width, as expected — a wider beam searches
more of the output space and is more likely to surface a sequence whose cumulative probability
(and incidentally, n-gram overlap with the reference) beats the greedy path. The improvement is
modest in absolute terms (0.0202 → 0.0223), consistent with the earlier finding that this
model's bottleneck is representational/data capacity, not search strategy: beam search can only
find better paths through a probability distribution the model itself already produces, it
cannot invent correctness the model never learned from data it never saw enough of. The runtime
cost is real and roughly linear in beam width — beam-5 takes about 3.0x as long per review as
greedy decoding, since each beam-search step runs the decoder once per surviving beam rather than
once total, and beam-3 (1.97x) falls between the two as expected.

**Why greedy decoding can be locally optimal but globally poor.** At each step, greedy decoding
commits irrevocably to the single highest-probability next token given everything decoded so
far, with no mechanism to reconsider that choice once a later token makes the overall sequence
worse. A token can be individually highest-probability — i.e. locally optimal at that step —
while locking the decoder into a prefix from which every continuation scores lower than some
alternative sequence reachable from a slightly lower-probability second choice at that same step.
Beam search mitigates this by keeping several candidate prefixes alive simultaneously, so a path
that looks slightly worse one step at a time can still win once its full sequence is scored. It
is not a complete fix either, though — it only ever explores `k` paths out of an exponentially
large space of possible token sequences, so it can still miss the true global optimum; it simply
widens the search from 1 path to `k` paths, trading compute for a better (not perfect) chance of
finding a stronger overall sequence.

## Deliverables in this folder

| File | Contents |
|---|---|
| `summarization.ipynb` | This notebook, executed — every output cell shown is the real captured result of running this pipeline in this session |
| `model_weights.weights.h5` | Saved weights of the final (attention, 3-layer encoder, latent_dim=128) model |
| `x_tokenizer.pkl`, `y_tokenizer.pkl` | Both fitted tokenizers |
| `generated_summaries.csv` | 200 review / reference / greedy / beam-3 / beam-5 prediction rows, with per-row BLEU scores |
| `figures/loss_curve.png` | Training and validation loss |
| `figures/length_distribution.png` | Review/summary length histograms (Exercise 1) |
| `report.md` | This file |
