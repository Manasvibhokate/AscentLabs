# IPL Stats Explorer

An interactive dashboard exploring IPL match wins and scoring patterns with Python, Pandas, Streamlit, and Plotly.

## What the dashboard shows

- Teams with the most match wins
- Average first-innings scores by season
- Venues with higher average first-innings scores
- Interactive controls for team count and minimum matches per venue

## Dataset

The dataset includes 756 matches across 12 seasons, from 2008 to 2019. It contains match-level data (`matches.csv`) and ball-by-ball data (`deliveries.csv`).

Source: [Add the dataset page title and link here]

## Findings

- Mumbai Indians have the most wins in this dataset, with 109.
- The average first-innings score peaks around 180 runs in 2018.
- Venue averages depend on how many matches were played at each ground; use the dashboard slider when comparing them.

## Run the dashboard

From the project folder, install the packages:

```bash
python -m pip install -r requirements.txt