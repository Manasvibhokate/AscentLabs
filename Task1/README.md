# Task 1: IPL Stats Explorer

Explore wins, first-innings scoring by season, and high-scoring venues using the supplied IPL match kit.

## Dataset

The notebook and dashboard read `data/ipl_matches.csv` when available and otherwise load the [kit CSV from Google Drive](https://drive.google.com/file/d/1xsxgcX4o1APZwmUvzyehLrnxq5rtNox0/view). The older `matches.csv` and `deliveries.csv` remain in the repository for the bonus project.

## Notebook

[Open the executed Colab notebook](https://colab.research.google.com/github/Manasvibhokate/AscentLabs/blob/main/Task1/Task1_IPL_Stats_Explorer.ipynb)

## Dashboard

From the Task1 directory run

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Findings

The kit contains 1,243 matches from 2008 to 2026. Mumbai Indians recorded 157 wins, the most in the kit. Nine matches had no recorded winner.

Average first-innings scoring rose from 161.0 runs in 2008 to 193.0 in 2026, with a dip from 169.5 in 2020 to 159.3 in 2021. Among venues with at least 10 matches, Himachal Pradesh Cricket Association Stadium, Dharamsala led with 191.2 runs across 19 matches. Averages do not account for team strength or match conditions.
