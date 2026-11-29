"""
Lab 9 - Exercises 2 and 3: ablation studies.

Exercise 2: remove the attention layer entirely, retrain, compare BLEU and
sample outputs against the attention model.

Exercise 3: reduce the encoder from 3 stacked LSTM layers to 1, report the
change in parameter count, training time and BLEU.

Usage:
  python3 07_ablation.py no_attention
  python3 07_ablation.py single_layer
"""

import sys
import time
import pickle
import numpy as np
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Input, LSTM, Embedding, Dense, Concatenate, TimeDistributed, RepeatVector
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping
from attention import AttentionLayer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

MODE = sys.argv[1]  # "no_attention" or "single_layer"
assert MODE in ("no_attention", "single_layer")

data = np.load("arrays.npz")
X_train, X_test = data["X_train"], data["X_test"]
y_train, y_test = data["y_train"], data["y_test"]

with open("config.pkl", "rb") as f:
    config = pickle.load(f)
max_text_len = config["max_text_len"]
max_summary_len = config["max_summary_len"]
X_voc = config["X_voc"]
y_voc = config["y_voc"]

with open("x_tokenizer.pkl", "rb") as f:
    X_tokenizer = pickle.load(f)
with open("y_tokenizer.pkl", "rb") as f:
    y_tokenizer = pickle.load(f)

reverse_target_word_index = y_tokenizer.index_word
reverse_source_word_index = X_tokenizer.index_word
target_word_index = y_tokenizer.word_index
start_token = target_word_index["sostok"]
end_token = target_word_index.get("eostok")

latent_dim = 128
embedding_dim = 128

K.clear_session()

encoder_inputs = Input(shape=(max_text_len,), name="encoder_inputs")
enc_emb = Embedding(X_voc, embedding_dim, trainable=True, name="encoder_embedding")(encoder_inputs)

if MODE == "single_layer":
    encoder_outputs, state_h, state_c = LSTM(
        latent_dim, return_sequences=True, return_state=True, name="encoder_lstm_1")(enc_emb)
else:
    e1, h1, c1 = LSTM(latent_dim, return_sequences=True, return_state=True, name="encoder_lstm_1")(enc_emb)
    e2, h2, c2 = LSTM(latent_dim, return_sequences=True, return_state=True, name="encoder_lstm_2")(e1)
    encoder_outputs, state_h, state_c = LSTM(
        latent_dim, return_sequences=True, return_state=True, name="encoder_lstm_3")(e2)

decoder_inputs = Input(shape=(None,), name="decoder_inputs")
dec_emb_layer = Embedding(y_voc, embedding_dim, trainable=True, name="decoder_embedding")
dec_emb = dec_emb_layer(decoder_inputs)

decoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True, name="decoder_lstm")
decoder_outputs, decoder_fwd_state, decoder_back_state = decoder_lstm(
    dec_emb, initial_state=[state_h, state_c])

if MODE == "no_attention":
    decoder_dense = TimeDistributed(Dense(y_voc, activation="softmax"), name="output_layer")
    decoder_outputs_final = decoder_dense(decoder_outputs)
else:
    attn_layer = AttentionLayer(name="attention_layer")
    attn_out, attn_states = attn_layer([encoder_outputs, decoder_outputs])
    decoder_concat_input = Concatenate(axis=-1, name="concat_layer")([decoder_outputs, attn_out])
    decoder_dense = TimeDistributed(Dense(y_voc, activation="softmax"), name="output_layer")
    decoder_outputs_final = decoder_dense(decoder_concat_input)

model = Model([encoder_inputs, decoder_inputs], decoder_outputs_final)
model.summary()
n_params = model.count_params()
print(f"\nTotal trainable parameters: {n_params}")

model.compile(optimizer="rmsprop", loss="sparse_categorical_crossentropy")

es = EarlyStopping(monitor="val_loss", mode="min", verbose=1, patience=4, restore_best_weights=True)

start = time.time()
history = model.fit(
    [X_train, y_train[:, :-1]],
    y_train.reshape(y_train.shape[0], y_train.shape[1], 1)[:, 1:],
    epochs=30,
    callbacks=[es],
    batch_size=64,
    validation_data=(
        [X_test, y_test[:, :-1]],
        y_test.reshape(y_test.shape[0], y_test.shape[1], 1)[:, 1:],
    ),
)
elapsed = time.time() - start
epochs_run = len(history.history["loss"])
best_val_loss = min(history.history["val_loss"])
print(f"\nTraining finished in {elapsed:.1f}s, {epochs_run} epochs, best val_loss={best_val_loss:.4f}")

weights_path = f"ablation_{MODE}.weights.h5"
model.save_weights(weights_path)
print(f"Saved {weights_path}")

# ---------------- inference models for this ablation ----------------
encoder_model = Model(inputs=encoder_inputs, outputs=[encoder_outputs, state_h, state_c])

dec_state_input_h = Input(shape=(latent_dim,))
dec_state_input_c = Input(shape=(latent_dim,))
dec_hidden_state_input = Input(shape=(max_text_len, latent_dim))
dec_emb2 = dec_emb_layer(decoder_inputs)
decoder_outputs2, state_h2_, state_c2_ = decoder_lstm(
    dec_emb2, initial_state=[dec_state_input_h, dec_state_input_c])

if MODE == "no_attention":
    decoder_outputs2_final = decoder_dense(decoder_outputs2)
    decoder_model = Model(
        [decoder_inputs] + [dec_hidden_state_input, dec_state_input_h, dec_state_input_c],
        [decoder_outputs2_final] + [state_h2_, state_c2_])
else:
    attn_out_inf, attn_states_inf = attn_layer([dec_hidden_state_input, decoder_outputs2])
    decoder_inf_concat = Concatenate(axis=-1)([decoder_outputs2, attn_out_inf])
    decoder_outputs2_final = decoder_dense(decoder_inf_concat)
    decoder_model = Model(
        [decoder_inputs] + [dec_hidden_state_input, dec_state_input_h, dec_state_input_c],
        [decoder_outputs2_final] + [state_h2_, state_c2_])


def decode_greedy(input_seq):
    e_out, e_h, e_c = encoder_model.predict(input_seq, verbose=0)
    target_seq = np.zeros((1, 1))
    target_seq[0, 0] = start_token
    decoded = []
    h, c = e_h, e_c
    for _ in range(max_summary_len):
        output_tokens, h, c = decoder_model.predict([target_seq, e_out, h, c], verbose=0)
        sampled_idx = np.argmax(output_tokens[0, -1, :])
        if sampled_idx == 0 or sampled_idx == end_token:
            break
        decoded.append(reverse_target_word_index.get(sampled_idx, ""))
        target_seq = np.zeros((1, 1))
        target_seq[0, 0] = sampled_idx
    return " ".join(decoded)


def seq2summary(seq):
    words = []
    for i in seq:
        if i != 0 and i != start_token and i != end_token:
            words.append(reverse_target_word_index[i])
    return " ".join(words)


smoothing = SmoothingFunction().method1
N_EVAL = 150
bleu_scores = []
samples = []
for i in range(N_EVAL):
    input_seq = X_test[i].reshape(1, max_text_len)
    ref = seq2summary(y_test[i])
    pred = decode_greedy(input_seq)
    score = sentence_bleu([ref.split()], pred.split(), smoothing_function=smoothing) if pred else 0.0
    bleu_scores.append(score)
    if i < 5:
        samples.append((ref, pred))

mean_bleu = float(np.mean(bleu_scores))
print(f"\nMean BLEU over {N_EVAL} validation reviews ({MODE}): {mean_bleu:.4f}")

with open(f"ablation_{MODE}_results.pkl", "wb") as f:
    pickle.dump({
        "mode": MODE,
        "n_params": n_params,
        "elapsed_sec": elapsed,
        "epochs_run": epochs_run,
        "best_val_loss": best_val_loss,
        "mean_bleu": mean_bleu,
        "samples": samples,
    }, f)
print(f"Saved ablation_{MODE}_results.pkl")
