import pandas as pd
import streamlit as st
import plotly.express as px
from pathlib import Path

st.set_page_config(page_title="IPL Stats Explorer")
st.title("IPL Stats Explorer")

@st.cache_data
def load_matches():
    root = Path(__file__).resolve().parent
    local = root / "data" / "ipl_matches.csv"
    url = "https://drive.google.com/uc?export=download&id=1xsxgcX4o1APZwmUvzyehLrnxq5rtNox0"
    return pd.read_csv(local if local.exists() else url)

matches = load_matches()
a, b, c = st.columns(3)
a.metric("Matches", f"{len(matches):,}")
b.metric("Seasons", matches.season.nunique())
c.metric("Venues", matches.venue.nunique())

st.header("Team wins")
top_n = st.slider("Teams to display", 5, 15, 10)
wins = matches.winner.dropna().value_counts().head(top_n).rename_axis("team").reset_index(name="wins")
st.plotly_chart(px.bar(wins, x="wins", y="team", orientation="h"), use_container_width=True)

st.header("Scoring by season")
scores = matches.groupby("season", as_index=False).first_innings_runs.mean()
st.plotly_chart(px.line(scores, x="season", y="first_innings_runs", markers=True), use_container_width=True)

st.header("High-scoring venues")
minimum = st.slider("Minimum matches per venue", 1, 50, 10)
venues = matches.groupby("venue", as_index=False).agg(avg_score=("first_innings_runs", "mean"), matches=("match_id", "size"))
venues = venues[venues.matches >= minimum].sort_values("avg_score", ascending=False).head(10)
st.plotly_chart(px.bar(venues, x="avg_score", y="venue", orientation="h"), use_container_width=True)
st.dataframe(venues)
st.caption("Team names are retained as recorded. Matches without a winner are excluded from win counts.")
