# Task 4: Scam Message Detector

Train a basic text classifier to recognize messages labeled as spam or legitimate. The model learns from the UCI SMS Spam Collection using TF-IDF text features and a Multinomial Naive Bayes classifier.

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scam_message_detector.py
```

The script fetches the dataset from UCI when it runs, so an internet connection is needed the first time. The dataset contains 5,574 labeled SMS messages. UCI provides it under a CC BY 4.0 license; please include attribution if you reuse or share the dataset. Source: [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection). Citation: Almeida & Hidalgo (2011), DOI [10.24432/C5CC84](https://doi.org/10.24432/C5CC84).

## What to explore

- Compare the model's precision and recall for spam. Which matters more for this use?
- Change the TF-IDF options or classifier and compare the test results.
- Try your own sample message after the report prints.

## Important dataset limitation

The source labels messages as `ham` or `spam`, not specifically as fraud or scam. This older corpus is not India-specific and does not focus on KYC or lottery messages. Treat `spam` as a rough scam-like label for this learning exercise; the model is not a reliable real-world security filter.

