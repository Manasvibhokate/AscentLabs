
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="IPL Stats Explorer")
st.title("IPL Stats Explorer")

matches = pd.read_csv("data/matches.csv")
deliveries = pd.read_csv("data/deliveries.csv")

st.subheader("Dataset overview")

col1, col2, col3 = st.columns(3)

col1.metric("Matches", f"{len(matches):,}")
col2.metric("Seasons", matches["season"].nunique())
col3.metric("Venues", matches["venue"].nunique())

st.header("🏆 Team wins")


top_n = st.slider("Number of teams to display", 5, 15, 10)

wins = (
    matches["winner"]
    .dropna()
    .value_counts()
    .head(top_n)
    .sort_values()
    .rename_axis("team")
    .reset_index(name="wins")
)

fig = px.bar(
    wins,
    x="wins",
    y="team",
    orientation="h",
    text="wins",
    title=f"Top {top_n} teams by match wins",
    labels={"wins": "Matches won", "team": "Team"},
)

st.plotly_chart(fig, use_container_width=True)

st.header("📈 Average first-innings score by season")

first_innings_scores = (
    deliveries[deliveries["inning"] == 1]
    .groupby("match_id", as_index=False)["total_runs"]
    .sum()
    .rename(columns={"total_runs": "first_innings_score"})
)

season_scores = matches[["id", "season"]].merge(
    first_innings_scores,
    left_on="id",
    right_on="match_id",
)

season_scores = (
    season_scores.groupby("season", as_index=False)["first_innings_score"]
    .mean()
)

fig = px.line(
    season_scores,
    x="season",
    y="first_innings_score",
    markers=True,
    title="Average first-innings score by IPL season",
    labels={
        "season": "Season",
        "first_innings_score": "Average runs",
    },
)

st.plotly_chart(fig, use_container_width=True)

st.header("🏟️ Venue scoring")

venue_scores = matches[["id", "venue"]].merge(
    first_innings_scores,
    left_on="id",
    right_on="match_id",
)

venue_scores = (
    venue_scores.dropna(subset=["venue"])
    .groupby("venue", as_index=False)
    .agg(
        average_score=("first_innings_score", "mean"),
        matches_played=("id", "count"),
    )
)

max_matches = int(venue_scores["matches_played"].max())

min_matches = st.slider(
    "Minimum matches at a venue",
    min_value=1,
    max_value=max_matches,
    value=min(5, max_matches),
)

eligible_venues = (
    venue_scores[venue_scores["matches_played"] >= min_matches]
    .nlargest(10, "average_score")
    .sort_values("average_score")
)

fig = px.bar(
    eligible_venues,
    x="average_score",
    y="venue",
    orientation="h",
    text="average_score",
    hover_data=["matches_played"],
    title="Venues with the highest average first-innings scores",
    labels={
        "average_score": "Average runs",
        "venue": "Venue",
        "matches_played": "Matches",
    },
)

st.plotly_chart(fig, use_container_width=True)
