
"""
Spam Detection - Complete Machine Learning Project
Author: Ashish Sharma
"""

import argparse
import pandas as pd
import joblib
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict", type=str, help="Message to classify")
    args = parser.parse_args()

    df = pd.read_csv("spam.csv")
    df["text"] = df["text"].apply(clean_text)

    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("model", MultinomialNB())
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred))

    joblib.dump(pipeline, "spam_model.pkl")
    print("\nModel saved as spam_model.pkl")

    if args.predict:
        msg = clean_text(args.predict)
        result = pipeline.predict([msg])[0]
        print("\nPrediction:", result)

if __name__ == "__main__":
    main()
