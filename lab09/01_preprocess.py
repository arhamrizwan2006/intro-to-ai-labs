"""
Lab 9 - Step 1: Load the Amazon Fine Food Reviews sample and clean the text.

This mirrors the cleaning approach in the assignment notebook: lowercase,
strip HTML, expand contractions, remove text in parentheses, remove
punctuation/numbers, remove stopwords from the review text (but NOT from
the summary, since short summaries lose too much meaning if stopwords are
stripped), and drop any rows that end up empty after cleaning.
"""

import numpy as np
import pandas as pd
import re
from bs4 import BeautifulSoup
from nltk.corpus import stopwords

stop_words = set(stopwords.words("english"))

contraction_mapping = {
    "ain't": "is not", "aren't": "are not", "can't": "cannot", "'cause": "because",
    "could've": "could have", "couldn't": "could not", "didn't": "did not",
    "doesn't": "does not", "don't": "do not", "hadn't": "had not",
    "hasn't": "has not", "haven't": "have not", "he'd": "he would",
    "he'll": "he will", "he's": "he is", "how'd": "how did",
    "how'd'y": "how do you", "how'll": "how will", "how's": "how is",
    "I'd": "I would", "I'd've": "I would have", "I'll": "I will",
    "I'll've": "I will have", "I'm": "I am", "I've": "I have",
    "i'd": "i would", "i'll": "i will", "i'm": "i am", "i've": "i have",
    "isn't": "is not", "it'd": "it would", "it'll": "it will",
    "it's": "it is", "let's": "let us", "ma'am": "madam",
    "mayn't": "may not", "might've": "might have", "mightn't": "might not",
    "must've": "must have", "mustn't": "must not", "needn't": "need not",
    "oughtn't": "ought not", "shan't": "shall not", "she'd": "she would",
    "she'll": "she will", "she's": "she is", "should've": "should have",
    "shouldn't": "should not", "that'd": "that would", "that's": "that is",
    "there'd": "there would", "there's": "there is", "they'd": "they would",
    "they'll": "they will", "they're": "they are", "they've": "they have",
    "wasn't": "was not", "we'd": "we would", "we'll": "we will",
    "we're": "we are", "we've": "we have", "weren't": "were not",
    "what'll": "what will", "what're": "what are", "what's": "what is",
    "what've": "what have", "where'd": "where did", "where's": "where is",
    "who'll": "who will", "who's": "who is", "won't": "will not",
    "wouldn't": "would not", "you'd": "you would", "you'll": "you will",
    "you're": "you are", "you've": "you have",
}


def text_cleaner(text, remove_stopwords):
    newString = text.lower()
    newString = BeautifulSoup(newString, "lxml").text
    newString = re.sub(r'\([^)]*\)', '', newString)
    newString = re.sub('"', '', newString)
    newString = ' '.join([contraction_mapping[t] if t in contraction_mapping else t for t in newString.split(" ")])
    newString = re.sub(r"'s\b", "", newString)
    newString = re.sub("[^a-zA-Z]", " ", newString)
    newString = re.sub('[m]{2,}', 'mm', newString)
    if remove_stopwords:
        tokens = [w for w in newString.split() if w not in stop_words]
    else:
        tokens = newString.split()
    long_words = [i for i in tokens if len(i) >= 3]
    return (" ".join(long_words)).strip()


def main():
    reviewsData = pd.read_csv("Reviews.csv")
    print("Raw shape:", reviewsData.shape)

    reviewsData.drop(
        ['Id', 'ProductId', 'UserId', 'ProfileName', 'HelpfulnessNumerator',
         'HelpfulnessDenominator', 'Score', 'Time'], axis=1, inplace=True)

    reviewsData.drop_duplicates(subset=['Text'], inplace=True)
    reviewsData.dropna(axis=0, inplace=True)
    print("After dedup/dropna:", reviewsData.shape)

    cleaned_text = [text_cleaner(t, remove_stopwords=True) for t in reviewsData['Text']]
    cleaned_summary = [text_cleaner(t, remove_stopwords=False) for t in reviewsData['Summary']]

    reviewsData['Cleaned_Text'] = cleaned_text
    reviewsData['Cleaned_Summary'] = cleaned_summary
    reviewsData['Cleaned_Text'] = reviewsData['Cleaned_Text'].replace('', np.nan)
    reviewsData.dropna(axis=0, inplace=True)
    print("After cleaning + dropping empties:", reviewsData.shape)

    print("\nBefore/after sample:")
    for i in range(3):
        print("Review  :", reviewsData['Text'].iloc[i][:120])
        print("Cleaned :", reviewsData['Cleaned_Text'].iloc[i][:120])
        print("Summary :", reviewsData['Summary'].iloc[i])
        print("Cleaned :", reviewsData['Cleaned_Summary'].iloc[i])
        print()

    reviewsData[['Cleaned_Text', 'Cleaned_Summary']].to_csv("cleaned.csv", index=False)
    print("Saved cleaned.csv")


if __name__ == "__main__":
    main()
