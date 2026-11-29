"""
Lab 9 - Home Assignment: compare greedy decoding against beam search
(width 3 and width 5) on the same N validation reviews, score each with
BLEU, and save everything needed for the report and generated_summaries.csv.

Usage: python3 06_beam_bleu.py [N]   (default N=200, as the assignment asks)
"""

import sys
import time
import pickle
import numpy as np
import pandas as pd
from tensorflow.keras.layers import Input, LSTM, Embedding, Dense, Concatenate, TimeDistributed
from tensorflow.keras.models import Model
from attention import AttentionLayer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200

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

data = np.load("arrays.npz")
X_test, y_test = data["X_test"], data["y_test"]

reverse_target_word_index = y_tokenizer.index_word
reverse_source_word_index = X_tokenizer.index_word
target_word_index = y_tokenizer.word_index
start_token = target_word_index["sostok"]
end_token = target_word_index.get("eostok")

latent_dim = 128
embedding_dim = 128

# ---------------- rebuild architecture (must match training exactly) ----------------
encoder_inputs = Input(shape=(max_text_len,), name="encoder_inputs")
enc_emb_layer = Embedding(X_voc, embedding_dim, trainable=True, name="encoder_embedding")
enc_emb = enc_emb_layer(encoder_inputs)

encoder_lstm1 = LSTM(latent_dim, return_sequences=True, return_state=True, name="encoder_lstm_1")
encoder_output1, state_h1, state_c1 = encoder_lstm1(enc_emb)
encoder_lstm2 = LSTM(latent_dim, return_sequences=True, return_state=True, name="encoder_lstm_2")
encoder_output2, state_h2, state_c2 = encoder_lstm2(encoder_output1)
encoder_lstm3 = LSTM(latent_dim, return_sequences=True, return_state=True, name="encoder_lstm_3")
encoder_outputs, state_h, state_c = encoder_lstm3(encoder_output2)

decoder_inputs = Input(shape=(None,), name="decoder_inputs")
dec_emb_layer = Embedding(y_voc, embedding_dim, trainable=True, name="decoder_embedding")
dec_emb = dec_emb_layer(decoder_inputs)
decoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True, name="decoder_lstm")
decoder_outputs, decoder_fwd_state, decoder_back_state = decoder_lstm(
    dec_emb, initial_state=[state_h, state_c])

attn_layer = AttentionLayer(name="attention_layer")
attn_out, attn_states = attn_layer([encoder_outputs, decoder_outputs])
decoder_concat_input = Concatenate(axis=-1, name="concat_layer")([decoder_outputs, attn_out])
decoder_dense = TimeDistributed(Dense(y_voc, activation="softmax"), name="output_layer")
decoder_outputs_final = decoder_dense(decoder_concat_input)

model = Model([encoder_inputs, decoder_inputs], decoder_outputs_final)
model.load_weights("model_weights.weights.h5")

encoder_model = Model(inputs=encoder_inputs, outputs=[encoder_outputs, state_h, state_c])

dec_state_input_h = Input(shape=(latent_dim,))
dec_state_input_c = Input(shape=(latent_dim,))
dec_hidden_state_input = Input(shape=(max_text_len, latent_dim))
dec_emb2 = dec_emb_layer(decoder_inputs)
decoder_outputs2, state_h2_, state_c2_ = decoder_lstm(
    dec_emb2, initial_state=[dec_state_input_h, dec_state_input_c])
attn_out_inf, attn_states_inf = attn_layer([dec_hidden_state_input, decoder_outputs2])
decoder_inf_concat = Concatenate(axis=-1)([decoder_outputs2, attn_out_inf])
decoder_outputs2_final = decoder_dense(decoder_inf_concat)
decoder_model = Model(
    [decoder_inputs] + [dec_hidden_state_input, dec_state_input_h, dec_state_input_c],
    [decoder_outputs2_final] + [state_h2_, state_c2_])

print(f"Models rebuilt and weights loaded. Running on N={N} validation reviews.")


def seq2text(seq):
    return " ".join(reverse_source_word_index[i] for i in seq if i != 0)


def seq2summary(seq):
    words = []
    for i in seq:
        if i != 0 and i != start_token and i != end_token:
            words.append(reverse_target_word_index[i])
    return " ".join(words)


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


def decode_beam(input_seq, beam_width):
    e_out, e_h, e_c = encoder_model.predict(input_seq, verbose=0)
    beams = [([start_token], 0.0, e_h, e_c, False)]
    for _ in range(max_summary_len):
        all_candidates = []
        for seq, score, h, c, finished in beams:
            if finished:
                all_candidates.append((seq, score, h, c, finished))
                continue
            target_seq = np.zeros((1, 1))
            target_seq[0, 0] = seq[-1]
            output_tokens, new_h, new_c = decoder_model.predict([target_seq, e_out, h, c], verbose=0)
            probs = np.clip(output_tokens[0, -1, :], 1e-12, 1.0)
            top_idx = np.argsort(probs)[-beam_width:]
            for idx in top_idx:
                log_p = np.log(probs[idx])
                new_seq = seq + [int(idx)]
                new_finished = (idx == end_token) or (idx == 0)
                all_candidates.append((new_seq, score + log_p, new_h, new_c, new_finished))
        all_candidates.sort(key=lambda x: x[1] / max(1, len(x[0])), reverse=True)
        beams = all_candidates[:beam_width]
        if all(b[4] for b in beams):
            break
    best_seq = beams[0][0]
    words = []
    for idx in best_seq[1:]:
        if idx == 0 or idx == end_token:
            break
        words.append(reverse_target_word_index.get(idx, ""))
    return " ".join(words)


smoothing = SmoothingFunction().method1
N = min(N, len(X_test))

rows = []
bleu_greedy, bleu_beam3, bleu_beam5 = [], [], []
t_greedy, t_beam3, t_beam5 = 0.0, 0.0, 0.0

start_all = time.time()
for i in range(N):
    input_seq = X_test[i].reshape(1, max_text_len)
    review = seq2text(X_test[i])
    reference = seq2summary(y_test[i])
    ref_tokens = reference.split()

    t0 = time.time()
    pred_greedy = decode_greedy(input_seq)
    t_greedy += time.time() - t0

    t0 = time.time()
    pred_beam3 = decode_beam(input_seq, beam_width=3)
    t_beam3 += time.time() - t0

    t0 = time.time()
    pred_beam5 = decode_beam(input_seq, beam_width=5)
    t_beam5 += time.time() - t0

    def bleu(ref_tokens, hyp_tokens):
        if len(hyp_tokens) == 0:
            return 0.0
        return sentence_bleu([ref_tokens], hyp_tokens, smoothing_function=smoothing)

    bg = bleu(ref_tokens, pred_greedy.split())
    b3 = bleu(ref_tokens, pred_beam3.split())
    b5 = bleu(ref_tokens, pred_beam5.split())
    bleu_greedy.append(bg)
    bleu_beam3.append(b3)
    bleu_beam5.append(b5)

    rows.append({
        "review": review, "reference": reference,
        "pred_greedy": pred_greedy, "pred_beam3": pred_beam3, "pred_beam5": pred_beam5,
        "bleu_greedy": bg, "bleu_beam3": b3, "bleu_beam5": b5,
    })

    if (i + 1) % 20 == 0:
        elapsed = time.time() - start_all
        print(f"  {i+1}/{N} done, elapsed {elapsed:.1f}s, "
              f"mean BLEU so far: greedy={np.mean(bleu_greedy):.4f} "
              f"beam3={np.mean(bleu_beam3):.4f} beam5={np.mean(bleu_beam5):.4f}")

total_elapsed = time.time() - start_all
print(f"\nDone. {N} reviews in {total_elapsed:.1f}s")
print(f"Mean decode time per review: greedy={t_greedy/N:.3f}s beam3={t_beam3/N:.3f}s beam5={t_beam5/N:.3f}s")
print(f"Mean BLEU: greedy={np.mean(bleu_greedy):.4f} beam3={np.mean(bleu_beam3):.4f} beam5={np.mean(bleu_beam5):.4f}")

df = pd.DataFrame(rows)
df.to_csv("generated_summaries.csv", index=False)
print("Saved generated_summaries.csv")

with open("bleu_results.pkl", "wb") as f:
    pickle.dump({
        "N": N,
        "bleu_greedy": bleu_greedy, "bleu_beam3": bleu_beam3, "bleu_beam5": bleu_beam5,
        "t_greedy_per": t_greedy / N, "t_beam3_per": t_beam3 / N, "t_beam5_per": t_beam5 / N,
        "total_elapsed": total_elapsed,
    }, f)
print("Saved bleu_results.pkl")
