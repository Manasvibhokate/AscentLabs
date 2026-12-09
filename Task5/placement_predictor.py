"""Beginner-friendly placement outcome classifier.

Downloads the CC0 campus recruitment training CSV on first run, explores it,
trains a Random Forest, reports test metrics and feature importance, then asks
for a sample student profile.
"""
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).parent / "data"
DATA_PATH = DATA_DIR / "student_placement.csv"
DATA_URL = (
    "https://huggingface.co/datasets/Krooz/Campus_Recruitment_CSV/"
    "resolve/main/raw_datasets/train.csv"
)
FEATURES = ["CGPA", "Internships", "SoftSkillsRating"]
TARGET = "PlacementStatus"


def load_data():
    """Download the public sample once, then read it from the data folder."""
    DATA_DIR.mkdir(exist_ok=True)
    if not DATA_PATH.exists():
        print("Downloading the sample placement dataset...")
        urlretrieve(DATA_URL, DATA_PATH)

    data = pd.read_csv(DATA_PATH)
    required = FEATURES + [TARGET]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return data.dropna(subset=required)


def main():
    data = load_data()
    print(f"Loaded {len(data):,} student records.\n")
    print("Placement outcome counts:")
    print(data[TARGET].value_counts(), "\n")

    # Compare average profile values by observed outcome as a first exploration.
    print("Average feature values by placement outcome:")
    print(data.groupby(TARGET)[FEATURES].mean().round(2), "\n")

    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"Test accuracy: {accuracy_score(y_test, predictions):.3f}")
    print("\nClass-by-class report:")
    print(classification_report(y_test, predictions, zero_division=0))

    importance = pd.Series(
        model.feature_importances_, index=FEATURES
    ).sort_values()
    print("Feature importance (relative, for this fitted model):")
    print(importance.sort_values(ascending=False).round(3))

    output_dir = Path(__file__).parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    ax = importance.plot(kind="barh", color="#4c91c7", title="Feature importance")
    ax.set_xlabel("Relative importance")
    ax.set_ylabel("Input feature")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close()

    ConfusionMatrixDisplay.from_predictions(y_test, predictions, cmap="Blues")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()
    print(f"\nCharts saved in: {output_dir}")

    # Use a real example profile from the public dataset for a transparent demo.
    print("\nTry one sample profile.")
    try:
        cgpa = float(input("CGPA (dataset range 6.5–9.1): "))
        internships = int(input("Completed internships (0–2): "))
        soft_skills = float(input("Soft skills rating (3.0–4.8): "))
    except ValueError:
        print("Please enter numbers in the requested format.")
        return

    sample = pd.DataFrame(
        [[cgpa, internships, soft_skills]], columns=FEATURES
    )
    predicted = model.predict(sample)[0]
    probabilities = model.predict_proba(sample)[0]
    probability_by_label = dict(zip(model.classes_, probabilities))
    placed_probability = probability_by_label.get("Placed", 0.0)

    print(f"\nModel label: {predicted}")
    print(f"Model estimated placed probability: {placed_probability:.1%}")
    print("This is a learning demo, not a reliable real-world placement decision.")


if __name__ == "__main__":
    main()
