"""
Lab 9 - Step 2: Length analysis, START/END tokens, train/val split, tokenization.
"""

import numpy as np
import pandas as pd
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

df_clean = pd.read_csv("cleaned.csv")
df_clean.dropna(inplace=True)
print("Loaded cleaned rows:", df_clean.shape)

# --- length analysis ---
text_word_count = [len(str(t).split()) for t in df_clean['Cleaned_Text']]
summary_word_count = [len(str(t).split()) for t in df_clean['Cleaned_Summary']]

import os
os.makedirs("figures", exist_ok=True)
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.hist(text_word_count, bins=30)
plt.title("Review length (words)")
plt.subplot(1, 2, 2)
plt.hist(summary_word_count, bins=30)
plt.title("Summary length (words)")
plt.tight_layout()
plt.savefig("figures/length_distribution.png", dpi=120)
plt.close()
print("Saved figures/length_distribution.png")

max_text_len = 40
max_summary_len = 10

frac_text = sum(1 for c in text_word_count if c <= max_text_len) / len(text_word_count)
frac_summary = sum(1 for c in summary_word_count if c <= max_summary_len) / len(summary_word_count)
print(f"max_text_len={max_text_len} covers {frac_text:.3%} of reviews")
print(f"max_summary_len={max_summary_len} covers {frac_summary:.3%} of summaries")

# --- START/END tokens ---
cleaned_text = np.array(df_clean['Cleaned_Text'])
cleaned_summary = np.array(df_clean['Cleaned_Summary'])

short_text = []
short_summary = []
for i in range(len(cleaned_text)):
    if len(str(cleaned_summary[i]).split()) <= max_summary_len and len(str(cleaned_text[i]).split()) <= max_text_len:
        short_text.append(cleaned_text[i])
        short_summary.append(cleaned_summary[i])

work_df = pd.DataFrame({'text': short_text, 'summary': short_summary})
work_df['summary'] = work_df['summary'].apply(lambda x: 'sostok ' + str(x) + ' eostok')
print("Rows kept after length filtering:", work_df.shape)

# --- train / validation split ---
X_train, X_test, y_train, y_test = train_test_split(
    np.array(work_df['text']), np.array(work_df['summary']),
    test_size=0.2, random_state=0, shuffle=True)
print("Train:", X_train.shape, "Test:", X_test.shape)

# --- tokenize reviews (X) ---
X_tokenizer_full = Tokenizer()
X_tokenizer_full.fit_on_texts(list(X_train))

thresh = 4
cnt, tot_cnt = 0, 0
for key, value in X_tokenizer_full.word_counts.items():
    tot_cnt += 1
    if value < thresh:
        cnt += 1
print(f"Review vocab: {tot_cnt} total words, {cnt} are rare (<{thresh} occurrences)")

X_tokenizer = Tokenizer(num_words=tot_cnt - cnt)
X_tokenizer.fit_on_texts(list(X_train))

X_train_seq = X_tokenizer.texts_to_sequences(X_train)
X_test_seq = X_tokenizer.texts_to_sequences(X_test)

X_train_pad = pad_sequences(X_train_seq, maxlen=max_text_len, padding='post')
X_test_pad = pad_sequences(X_test_seq, maxlen=max_text_len, padding='post')

X_voc = X_tokenizer.num_words + 1
print("X_voc:", X_voc)

# --- tokenize summaries (y) ---
y_tokenizer_full = Tokenizer()
y_tokenizer_full.fit_on_texts(list(y_train))

thresh = 6
cnt, tot_cnt = 0, 0
for key, value in y_tokenizer_full.word_counts.items():
    tot_cnt += 1
    if value < thresh:
        cnt += 1
print(f"Summary vocab: {tot_cnt} total words, {cnt} are rare (<{thresh} occurrences)")

y_tokenizer = Tokenizer(num_words=tot_cnt - cnt)
y_tokenizer.fit_on_texts(list(y_train))

y_train_seq = y_tokenizer.texts_to_sequences(y_train)
y_test_seq = y_tokenizer.texts_to_sequences(y_test)

y_train_pad = pad_sequences(y_train_seq, maxlen=max_summary_len, padding='post')
y_test_pad = pad_sequences(y_test_seq, maxlen=max_summary_len, padding='post')

y_voc = y_tokenizer.num_words + 1
print("y_voc:", y_voc)

# --- remove rows whose summary is ONLY sostok+eostok (degenerate) ---
def keep_mask(y_arr):
    mask = []
    for row in y_arr:
        nonzero = np.count_nonzero(row)
        mask.append(nonzero != 2)
    return np.array(mask)

train_mask = keep_mask(y_train_pad)
test_mask = keep_mask(y_test_pad)

X_train_pad = X_train_pad[train_mask]
y_train_pad = y_train_pad[train_mask]
X_test_pad = X_test_pad[test_mask]
y_test_pad = y_test_pad[test_mask]

print("After removing degenerate rows -> train:", X_train_pad.shape, "test:", X_test_pad.shape)

# --- save everything needed for the next steps ---
np.savez("arrays.npz",
         X_train=X_train_pad, X_test=X_test_pad,
         y_train=y_train_pad, y_test=y_test_pad)

with open("x_tokenizer.pkl", "wb") as f:
    pickle.dump(X_tokenizer, f)
with open("y_tokenizer.pkl", "wb") as f:
    pickle.dump(y_tokenizer, f)

with open("config.pkl", "wb") as f:
    pickle.dump({
        "max_text_len": max_text_len,
        "max_summary_len": max_summary_len,
        "X_voc": X_voc,
        "y_voc": y_voc,
        "frac_text_covered": frac_text,
        "frac_summary_covered": frac_summary,
    }, f)

print("Saved arrays.npz, x_tokenizer.pkl, y_tokenizer.pkl, config.pkl")
