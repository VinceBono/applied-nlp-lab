"""Tiny illustrative maintenance-ticket text classification pipeline."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline


def train():
    texts = [
        "battery charging fault",
        "battery voltage low",
        "charger power failure",
        "hydraulic oil leak",
        "hydraulic pump fault",
        "oil pressure low",
    ]
    labels = ["electrical"] * 3 + ["hydraulic"] * 3
    # Fit vocabulary and classifier together on training text only.
    return make_pipeline(TfidfVectorizer(), MultinomialNB()).fit(texts, labels)


if __name__ == "__main__":
    model = train()
    print(
        classification_report(
            ["electrical", "hydraulic"],
            model.predict(["battery power low", "hydraulic oil pressure"]),
            zero_division=0,
        )
    )
