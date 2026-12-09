# Task 3: Car Price Predictor

Build a regression model that estimates a used car's selling price from its features. This project uses the CarDekho `Car details v3.csv` dataset, which includes make and model, year, kilometres driven, mileage, engine size, maximum power, and selling price.

## 1. Get the dataset

Download `Car details v3.csv` from [Vehicle Dataset from CarDekho on Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho). Create a `data` folder beside this README and save the file as `data/car_details.csv`.

The dataset is not included in this repository. Keep the original column names; the script cleans and converts the fields it uses.

## 2. Install and run

From this folder, create and activate a virtual environment, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python car_price_predictor.py
```

On macOS or Linux, activate with `source .venv/bin/activate`.

## What the script does

- Reads and checks the dataset.
- Extracts the brand from the listing name and converts unit-bearing fields such as `1248 CC` and `100 bhp` to numbers.
- Shows a small brand and price summary so you can inspect the data before modeling.
- Splits listings into training and test sets.
- Imputes missing values, scales numeric features, and encodes categories.
- Trains a Random Forest regression model and reports MAE, RMSE, and R² on the held-out test set.
- Prints the features the model relied on most.

## Try your own changes

Change the feature list in `prepare_data`, compare a different regressor, or adjust the train/test split. Record how the MAE, RMSE, and R² change. The model's feature importance is a starting point for exploration, not proof that a feature causes a price change.

