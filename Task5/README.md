# Task 5: Placement Predictor

Explore the supplied [placement_profiles.csv kit](https://drive.google.com/file/d/1HuJV_RbgnDV9J54NnZGFDOKWadFx8UIh/view) and train an educational random forest classifier.

## Run

Install Python 3.10 or newer, open a terminal in Task5 and run

```bash
python -m pip install -r requirements.txt
python placement_predictor.py
```

The script reads `data/placement_profiles.csv` if present, or loads the kit from Google Drive. Charts are saved in `outputs/`. The notebook `Task5_Placement_Predictor.ipynb` includes executed outputs and findings.

## Findings

The dataset contains 1,500 profiles, including 921 placed and 579 not placed. With a stratified 80/20 split, test accuracy was 80.67% against a 61.33% majority-class baseline. CGPA ranked first by held-out permutation importance, with a mean accuracy drop of 10.20 percentage points. Communication score followed at 5.83 points. Missing communication scores were imputed using the training median.

Student IDs and hostel residency were excluded. Results are specific to this dataset and split. This model is for learning and should not be used for real hiring decisions.
