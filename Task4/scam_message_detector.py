from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer


RANDOM_STATE = 42
DATA_PATH = Path(__file__).resolve().parent / "data" / "sms_spam_collection.tsv"


def load_messages():
    """Load the UCI SMS Spam Collection included with this project."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}.")

    data = pd.read_csv(
        DATA_PATH,
        sep="\t",
        header=None,
        names=["label", "message"],
        quoting=3,
        encoding="utf-8",
    )
    messages = data["message"].astype(str)
    labels = data["label"].astype(str).str.strip().str.lower()

    # UCI uses 'ham' for legitimate messages and 'spam' for spam messages.
    unexpected = set(labels.unique()) - {"ham", "spam"}
    if unexpected:
        raise ValueError(f"Unexpected labels in dataset: {sorted(unexpected)}")

    return messages, labels


def build_model():
    """Convert text into word features, then train a simple text classifier."""
    return Pipeline([
        ("text_features", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
        )),
        ("classifier", MultinomialNB()),
    ])


def main():
    messages, labels = load_messages()
    X_train, X_test, y_train, y_test = train_test_split(
        messages,
        labels,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    model = build_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"Training messages: {len(X_train):,}")
    print(f"Test messages:     {len(X_test):,}")
    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        labels=["ham", "spam"],
        target_names=["legitimate (ham)", "spam (scam-like)"],
        zero_division=0,
    ))
    print("Confusion matrix (rows=true, columns=predicted; ham then spam):")
    print(confusion_matrix(y_test, predictions, labels=["ham", "spam"]))

    message = input("\nType a message to classify (or press Enter to exit): ").strip()
    if message:
        prediction = model.predict([message])[0]
        if prediction == "spam":
            print("Prediction: spam / potentially scam-like")
        else:
            print("Prediction: legitimate-looking (ham)")
        print("This is a learning model; check suspicious messages with the organization through its official contact details.")


if __name__ == "__main__":
    main()

