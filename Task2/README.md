# Iris flower species classifier

A small first machine learning project using scikit-learn's classic Iris dataset. It splits the data into stratified training and test sets, scales the measurements, trains logistic regression, and reports accuracy, per-species metrics, and a confusion matrix.

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python iris_classifier.py
```

The split is reproducible (`random_state=42`) and uses 80% of the 150 measurements for training and 20% for evaluation.
