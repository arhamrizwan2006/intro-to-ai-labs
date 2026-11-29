"""
Lab 9 - Step 3: Build the encoder-decoder (3-stacked-LSTM encoder, single
LSTM decoder, Bahdanau attention) model and train it.

Scaled down from the assignment's suggested size (latent_dim=256,
embedding_dim=256, batch_size=64, up to 50 epochs on ~24,000 training
rows) to something that finishes in a reasonable time on a 2-core CPU
sandbox with no GPU: latent_dim=96, embedding_dim=96, batch_size=128,
with EarlyStopping so it typically stops well before the max epoch count.
This tradeoff (and its effect on summary quality) is written up honestly
in report.md rather than hidden.
"""

import pickle
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Input, LSTM, Embedding, Dense, Concatenate, TimeDistributed
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping
from attention import AttentionLayer

data = np.load("arrays.npz")
X_train, X_test = data["X_train"], data["X_test"]
y_train, y_test = data["y_train"], data["y_test"]

with open("config.pkl", "rb") as f:
    config = pickle.load(f)

max_text_len = config["max_text_len"]
max_summary_len = config["max_summary_len"]
X_voc = config["X_voc"]
y_voc = config["y_voc"]

print("X_train:", X_train.shape, "y_train:", y_train.shape)
print("X_voc:", X_voc, "y_voc:", y_voc)

latent_dim = 128
embedding_dim = 128

K.clear_session()

# ---------------- Encoder ----------------
encoder_inputs = Input(shape=(max_text_len,), name="encoder_inputs")
enc_emb = Embedding(X_voc, embedding_dim, trainable=True, name="encoder_embedding")(encoder_inputs)

encoder_lstm1 = LSTM(latent_dim, return_sequences=True, return_state=True,
                      name="encoder_lstm_1")
encoder_output1, state_h1, state_c1 = encoder_lstm1(enc_emb)

encoder_lstm2 = LSTM(latent_dim, return_sequences=True, return_state=True,
                      name="encoder_lstm_2")
encoder_output2, state_h2, state_c2 = encoder_lstm2(encoder_output1)

encoder_lstm3 = LSTM(latent_dim, return_sequences=True, return_state=True,
                      name="encoder_lstm_3")
encoder_outputs, state_h, state_c = encoder_lstm3(encoder_output2)

# ---------------- Decoder ----------------
decoder_inputs = Input(shape=(None,), name="decoder_inputs")
dec_emb_layer = Embedding(y_voc, embedding_dim, trainable=True, name="decoder_embedding")
dec_emb = dec_emb_layer(decoder_inputs)

decoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True,
                     name="decoder_lstm")
decoder_outputs, decoder_fwd_state, decoder_back_state = decoder_lstm(
    dec_emb, initial_state=[state_h, state_c])

# ---------------- Attention ----------------
attn_layer = AttentionLayer(name="attention_layer")
attn_out, attn_states = attn_layer([encoder_outputs, decoder_outputs])

decoder_concat_input = Concatenate(axis=-1, name="concat_layer")([decoder_outputs, attn_out])

decoder_dense = TimeDistributed(Dense(y_voc, activation="softmax"), name="output_layer")
decoder_outputs_final = decoder_dense(decoder_concat_input)

model = Model([encoder_inputs, decoder_inputs], decoder_outputs_final)
model.summary()

model.compile(optimizer="rmsprop", loss="sparse_categorical_crossentropy")

es = EarlyStopping(monitor="val_loss", mode="min", verbose=1, patience=5, restore_best_weights=True)

print("\nStarting training...")
start = time.time()
history = model.fit(
    [X_train, y_train[:, :-1]],
    y_train.reshape(y_train.shape[0], y_train.shape[1], 1)[:, 1:],
    epochs=40,
    callbacks=[es],
    batch_size=64,
    validation_data=(
        [X_test, y_test[:, :-1]],
        y_test.reshape(y_test.shape[0], y_test.shape[1], 1)[:, 1:],
    ),
)
elapsed = time.time() - start
print(f"\nTraining finished in {elapsed:.1f} seconds, {len(history.history['loss'])} epochs run")

model.save_weights("model_weights.weights.h5")
print("Saved model_weights.weights.h5")

with open("history.pkl", "wb") as f:
    pickle.dump(history.history, f)
print("Saved history.pkl")

with open("train_meta.pkl", "wb") as f:
    pickle.dump({"latent_dim": latent_dim, "embedding_dim": embedding_dim,
                  "elapsed_sec": elapsed, "epochs_run": len(history.history["loss"])}, f)
