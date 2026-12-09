# Task 5: Placement Predictor

Build a small classification project that explores student profile data and predicts the recorded placement outcome from three features.

## What is included

- `placement_predictor.py` downloads the sample CSV the first time it runs, summarizes it, trains a Random Forest classifier, reports test metrics, draws two charts, and prompts you to try a profile.
- `requirements.txt` lists the Python packages.
- The downloaded CSV and generated charts are kept in this folder's `data/` and `outputs/` folders after you run the program.

## Dataset

The script uses the [Campus Recruitment CSV dataset](https://huggingface.co/datasets/Krooz/Campus_Recruitment_CSV), licensed CC0-1.0. It includes CGPA, internship count, a soft skills rating, and a placed/not-placed label.

The assignment mentions a communication score. The selected dataset does not have a field with that exact meaning, so this project uses `SoftSkillsRating` as a rough proxy and keeps the original name. It also has other columns; this beginner version intentionally starts with just three inputs. Review the dataset card before adapting it.

## Run it yourself

1. Install Python 3.10 or newer.
2. Open a terminal in the `Task5` folder.
3. Install the listed packages:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Start the program:

   ```bash
   python placement_predictor.py
   ```

5. Enter CGPA, internships completed, and soft skills rating when prompted.

The first run needs an internet connection to download the CSV. Later runs use the saved local copy. Generated charts appear in `outputs/`.

## Learn from the code

The script separates the outcome label from the input features, creates a stratified train/test split, fits a classifier on the training portion, and checks it on records the model did not train on. Read the output carefully: accuracy alone can hide mistakes on a less common class. The classification report and confusion matrix give more detail.

Feature importance describes how this particular Random Forest used these inputs in this dataset. It does not prove that a feature causes placement.

## Important limitation

This is an educational exercise using a dataset described as campus recruitment data. Its representativeness and collection details are limited. The model's label and probabilities are not guarantees, and must not be used to decide a real person's eligibility, hiring, or access to education or employment. Do not upload personal student records.
