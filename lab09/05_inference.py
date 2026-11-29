"""
Lab 9 - Step 4/5: Rebuild the trained model's architecture, load the saved
weights, split it into separate encoder/decoder inference models, then
run greedy decoding plus beam search (width 3 and width 5) for the Home
Assignment, compute BLEU scores, and save generated summaries.
"""

import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, LSTM, Embedding, Dense, Concatenate, TimeDistributed
from tensorflow.keras.models import Model
from attention import AttentionLayer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# ---------------- reload config + tokenizers + data ----------------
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
X_train, X_test = data["X_train"], data["X_test"]
y_train, y_test = data["y_train"], data["y_test"]

reverse_target_word_index = y_tokenizer.index_word
reverse_source_word_index = X_tokenizer.index_word
target_word_index = y_tokenizer.word_index

latent_dim = 128
embedding_dim = 128

# ---------------- rebuild the exact training architecture ----------------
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
print("Loaded trained weights.")

# ---------------- inference models ----------------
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

print("Encoder/decoder inference models built.")


def seq2text(seq):
    return " ".join(reverse_source_word_index[i] for i in seq if i != 0)


def seq2summary(seq):
    words = []
    for i in seq:
        if i != 0 and i != target_word_index.get("sostok") and i != target_word_index.get("eostok"):
            words.append(reverse_target_word_index[i])
    return " ".join(words)


def decode_greedy(input_seq):
    e_out, e_h, e_c = encoder_model.predict(input_seq, verbose=0)
    target_seq = np.zeros((1, 1))
    target_seq[0, 0] = target_word_index["sostok"]

    stop = False
    decoded = []
    h, c = e_h, e_c
    while not stop:
        output_tokens, h, c = decoder_model.predict([target_seq, e_out, h, c], verbose=0)
        sampled_idx = np.argmax(output_tokens[0, -1, :])
        if sampled_idx == 0:
            stop = True
            continue
        sampled_token = reverse_target_word_index.get(sampled_idx, "")
        if sampled_token == "eostok" or len(decoded) >= max_summary_len - 1:
            stop = True
        else:
            decoded.append(sampled_token)
        target_seq = np.zeros((1, 1))
        target_seq[0, 0] = sampled_idx
    return " ".join(decoded)


def decode_beam(input_seq, beam_width=3):
    """Beam search decoding. Returns the highest log-probability sequence."""
    e_out, e_h, e_c = encoder_model.predict(input_seq, verbose=0)

    start_token = target_word_index["sostok"]
    end_token = target_word_index.get("eostok")

    # Each beam entry: (token_sequence, log_prob, h, c, finished)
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
            probs = output_tokens[0, -1, :]
            probs = np.clip(probs, 1e-12, 1.0)
            top_idx = np.argsort(probs)[-beam_width:]
            for idx in top_idx:
                log_p = np.log(probs[idx])
                new_seq = seq + [idx]
                new_finished = (idx == end_token) or (idx == 0)
                all_candidates.append((new_seq, score + log_p, new_h, new_c, new_finished))
        # keep best beam_width candidates (length-normalized)
        all_candidates.sort(key=lambda x: x[1] / max(1, len(x[0])), reverse=True)
        beams = all_candidates[:beam_width]
        if all(b[4] for b in beams):
            break

    best_seq, best_score, _, _, _ = beams[0]
    words = []
    for idx in best_seq[1:]:
        if idx == 0 or idx == end_token:
            break
        words.append(reverse_target_word_index.get(idx, ""))
    return " ".join(words)


if __name__ == "__main__":
    N_SAMPLES = 25
    smoothing = SmoothingFunction().method1

    print("\n=== Sample greedy decodes ===")
    rows = []
    for i in range(N_SAMPLES):
        review = seq2text(X_test[i])
        ref = seq2summary(y_test[i])
        pred_greedy = decode_greedy(X_test[i].reshape(1, max_text_len))
        rows.append((review, ref, pred_greedy))
        if i < 5:
            print(f"\nReview   : {review[:150]}")
            print(f"Reference: {ref}")
            print(f"Greedy   : {pred_greedy}")

    with open("sample_outputs.pkl", "wb") as f:
        pickle.dump(rows, f)
    print(f"\nSaved {len(rows)} sample greedy decodes to sample_outputs.pkl")
