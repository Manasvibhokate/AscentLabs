# Optional Bonus: Chat with Your Data

Ask questions in plain English about the IPL dataset already used by Task 1. The Streamlit app uses the OpenAI API when configured and available; otherwise it answers common wins, season, scoring, and venue questions directly from local summaries.

## What it can answer

The app prepares these facts from Task 1's CSV files:

- Total match wins by team
- Match wins by team in each season
- Average first-innings score by season
- Average first-innings score and number of matches at selected venues

For example, ask: “Which team had the most wins in 2019?” or “How did average first-innings scores change by season?”

The included IPL data covers **2008–2019**. It does not include 2023, so a question about 2023 should be answered as outside the available data. The assistant is instructed not to invent missing values. It can answer only from the summaries listed above.

## Before you start

- Python 3.10 or newer
- An OpenAI API key is optional. API requests may incur charges depending on your account and current pricing. Check the [official API pricing page](https://platform.openai.com/pricing).
- The complete repository layout, including `Task1/data/matches.csv` and `Task1/data/deliveries.csv`

When the API is available, the app sends the question, chat history, and grouped totals/averages to the API. It does **not** send the raw CSV rows. If the key is missing or an API request fails, the app switches to local answers from the same summaries. Do not enter private or sensitive information in the chat.

## Run it

Open a terminal in this `BonusTask` folder and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Optional: set your API key as an environment variable to enable AI-generated responses. Never paste it into `app.py` or commit it to GitHub. Without a key, the app still works in local data mode.

**Windows PowerShell:**

```powershell
$env:OPENAI_API_KEY="your-key-here"
streamlit run app.py
```

**macOS or Linux:**

```bash
export OPENAI_API_KEY="your-key-here"
streamlit run app.py
```

Optional: choose another model available to your API account by setting `OPENAI_MODEL`. The default is `gpt-6.1-sol`.

## How it works

1. It reads the two existing Task 1 CSVs.
2. Pandas calculates the win and scoring summaries.
3. Streamlit displays the chat and keeps the conversation in app memory.
4. The OpenAI Responses API turns the supplied summaries into a plain-language answer.

The model does not run Python or SQL against the CSV files. The answers are only as detailed as the computed summaries, and generated text can still make mistakes. Compare important numbers with the tables in Task 1.
