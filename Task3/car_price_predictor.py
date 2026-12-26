"""Task 3 car price regression using the supplied kit."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
URL = "https://drive.google.com/uc?export=download&id=1W8zsxdMHDrwFcVNm122TAOJ8875tEcJ8"
NUMERIC = ["year", "owners", "km_driven", "engine_cc", "horsepower", "mileage_kmpl", "seats"]
CATEGORICAL = ["brand", "model", "fuel", "transmission"]


def main():
    local = ROOT / "data" / "used_cars.csv"
    cars = pd.read_csv(local if local.exists() else URL)
    X, y = cars[NUMERIC + CATEGORICAL], cars["price_inr"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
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
        ("regressor", RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1
        ))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"MAE: INR {mean_absolute_error(y_test, pred):,.0f}")
    print(f"RMSE: INR {mean_squared_error(y_test, pred) ** 0.5:,.0f}")
    print(f"R2: {r2_score(y_test, pred):.4f}")
    print(f"Median baseline MAE: INR {mean_absolute_error(y_test, np.full(len(y_test), y_train.median())):,.0f}")
    result = permutation_importance(model, X_test, y_test, scoring="r2", n_repeats=5, random_state=42, n_jobs=1)
    print(pd.Series(result.importances_mean, index=X.columns).sort_values(ascending=False))


if __name__ == "__main__":
    main()
