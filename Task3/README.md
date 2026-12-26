# Task 3: Car Price Predictor

Explore the supplied used_cars.csv kit and predict used-car prices in INR with a random forest regressor.

## Dataset

The notebook and script read a local `data/used_cars.csv` if available and otherwise use the [kit CSV on Google Drive](https://drive.google.com/file/d/1W8zsxdMHDrwFcVNm122TAOJ8875tEcJ8/view). Download it from the kit to run locally without internet. The CSV is currently hosted on Drive.

## Run

```bash
python -m pip install -r requirements.txt
python car_price_predictor.py
```

Open [the Colab notebook](https://colab.research.google.com/github/Manasvibhokate/AscentLabs/blob/main/Task3/Task3_Car_Price_Predictor.ipynb) for executed charts, metrics and findings.

## Findings

The kit contains 2,400 listings. The model trained on 1,920 and tested on 480, using a fixed random split. Test R² was 0.9363, MAE was INR 97,922 and RMSE was INR 197,181. The median-price baseline MAE was INR 417,260.

Engine size ranked first by held-out permutation importance. Shuffling it reduced R² by 0.7700 on average. Feature importance describes predictive association on this split and does not establish causation.
