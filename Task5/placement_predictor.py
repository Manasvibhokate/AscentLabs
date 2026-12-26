"""Task 5: educational placement classifier using the supplied kit CSV."""
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
URL = "https://drive.google.com/uc?export=download&id=1HuJV_RbgnDV9J54NnZGFDOKWadFx8UIh"
NUMERIC = ["cgpa", "internships", "projects", "communication_score", "backlogs"]
CATEGORICAL = ["branch"]


def main():
    local = ROOT / "data" / "placement_profiles.csv"
    df = pd.read_csv(local if local.exists() else URL)
    print("Placement outcomes:", df["placed"].value_counts().to_dict())
    print(df.groupby("placed")[NUMERIC].mean().round(2))
    X, y = df[NUMERIC + CATEGORICAL], df["placed"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    prep = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore"))
        ]), CATEGORICAL)
    ])
    model = Pipeline([
        ("preprocess", prep),
        ("classifier", RandomForestClassifier(
            n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1
        ))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"Test accuracy: {accuracy_score(y_test, pred):.2%}")
    print(classification_report(y_test, pred, zero_division=0))
    result = permutation_importance(model, X_test, y_test, scoring="accuracy",
                                    n_repeats=10, random_state=42, n_jobs=-1)
    importance = pd.Series(result.importances_mean, index=X.columns).sort_values()
    print("Held-out permutation importance:")
    print(importance.sort_values(ascending=False))
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    ax = importance.plot.barh(title="Held-out permutation importance")
    ax.set_xlabel("Mean drop in accuracy")
    plt.tight_layout()
    plt.savefig(output / "feature_importance.png", dpi=150)
    plt.close()
    ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues")
    plt.tight_layout()
    plt.savefig(output / "confusion_matrix.png", dpi=150)
    plt.close()
    example = pd.DataFrame([{
        "cgpa": 8.0, "internships": 2, "projects": 3,
        "communication_score": 7.0, "backlogs": 0,
        "branch": X_train["branch"].mode().iloc[0]
    }])
    print("Fictional example prediction:", model.predict(example)[0])
    print("For learning only. Do not use for real hiring decisions.")


if __name__ == "__main__":
    main()
