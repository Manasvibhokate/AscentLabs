from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "car_details.csv"
TARGET = "selling_price"


def numeric_value(series: pd.Series) -> pd.Series:
    """Extract a number from values such as '1248 CC' or '100 bhp'."""
    return pd.to_numeric(
        series.astype("string").str.extract(r"([-+]?[0-9]*\.?[0-9]+)")[0],
        errors="coerce",
    )


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Download 'Car details v3.csv' "
            "as described in README.md and save it as data/car_details.csv."
        )

    data = pd.read_csv(DATA_PATH)
    data.columns = data.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)

    required = {TARGET, "name", "year", "km_driven"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    return data


def prepare_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Create a small, understandable feature set for the regression model."""
    data = data.copy()
    data[TARGET] = numeric_value(data[TARGET])
    data["year"] = numeric_value(data["year"])
    data["km_driven"] = numeric_value(data["km_driven"])

    # The first word in the listing name is the manufacturer (for example, Maruti).
    data["brand"] = data["name"].astype("string").str.strip().str.split().str[0]

    # These listing fields often contain units, so keep only their numeric values.
    for column in ["mileage", "engine", "max_power", "seats"]:
        if column in data.columns:
            data[column] = numeric_value(data[column])

    data = data.dropna(subset=[TARGET])
    data = data[data[TARGET] > 0]

    preferred_features = [
        "brand", "year", "km_driven", "fuel", "transmission",
        "mileage", "engine", "max_power", "seats",
    ]
    features = [column for column in preferred_features if column in data.columns]
    X = data[features]
    y = data[TARGET]
    return X, y


def main() -> None:
    data = load_data()
    print(f"Loaded {len(data):,} listings with {len(data.columns)} columns.")
    print("\nSample rows:")
    print(data.head())

    X, y = prepare_data(data)
    print("\nMedian price by brand (top 10 brands by listing count):")
    brand_summary = (
        pd.DataFrame({"brand": X["brand"], "price": y})
        .groupby("brand")
        .agg(listings=("price", "size"), median_price=("price", "median"))
        .sort_values("listings", ascending=False)
        .head(10)
    )
    print(brand_summary.to_string())

    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(exclude="number").columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])
    model = Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\nTest-set results:")
    print(f"Mean absolute error: ₹{mean_absolute_error(y_test, predictions):,.0f}")
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    print(f"Root mean squared error: ₹{rmse:,.0f}")
    print(f"R² score: {r2_score(y_test, predictions):.3f}")

    # These values offer one way to inspect which encoded features the forest used.
    names = model.named_steps["preprocessing"].get_feature_names_out()
    importance = model.named_steps["regressor"].feature_importances_
    top_features = pd.Series(importance, index=names).sort_values(ascending=False).head(10)
    print("\nTop 10 model features by importance:")
    print(top_features.to_string())


if __name__ == "__main__":
    main()

