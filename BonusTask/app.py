from pathlib import Path
import os
import re

import pandas as pd
import streamlit as st
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

st.set_page_config(page_title="Chat with IPL Data", page_icon="🏏")
st.title("🏏 Chat with Your IPL Data")
st.write(
    "Ask questions about match wins, seasons, average first-innings scores, "
    "or venues. Answers are based on the IPL CSV files used in Task 1."
)

BASE_DIR = Path(__file__).resolve().parent
MATCHES_PATH = BASE_DIR.parent / "Task1" / "data" / "matches.csv"
DELIVERIES_PATH = BASE_DIR.parent / "Task1" / "data" / "deliveries.csv"


@st.cache_data
def load_data():
    """Read the existing Task 1 files and prepare small factual summaries."""
    matches = pd.read_csv(MATCHES_PATH)
    deliveries = pd.read_csv(DELIVERIES_PATH)

    needed_matches = {"id", "season", "winner", "venue"}
    needed_deliveries = {"match_id", "inning", "total_runs"}
    if not needed_matches.issubset(matches.columns):
        raise ValueError(f"matches.csv needs these columns: {sorted(needed_matches)}")
    if not needed_deliveries.issubset(deliveries.columns):
        raise ValueError(
            f"deliveries.csv needs these columns: {sorted(needed_deliveries)}"
        )

    first_innings = (
        deliveries[deliveries["inning"] == 1]
        .groupby("match_id", as_index=False)["total_runs"]
        .sum()
        .rename(columns={"total_runs": "first_innings_score"})
    )
    scores_by_season = matches[["id", "season"]].merge(
        first_innings, left_on="id", right_on="match_id"
    )

    overall_wins = (
        matches["winner"].dropna().value_counts().rename_axis("team").reset_index(name="wins")
    )
    wins_by_season = (
        matches.dropna(subset=["winner"])
        .groupby(["season", "winner"])
        .size()
        .rename("wins")
        .reset_index()
        .sort_values(["season", "wins"], ascending=[True, False])
    )
    average_scores = (
        scores_by_season.groupby("season")["first_innings_score"]
        .mean().round(1).to_dict()
    )
    venue_summary = (
        matches[["id", "venue"]].merge(
            first_innings, left_on="id", right_on="match_id"
        )
        .dropna(subset=["venue"])
        .groupby("venue")
        .agg(
            matches_played=("id", "count"),
            average_first_innings=("first_innings_score", "mean"),
        )
        .round(1)
        .sort_values("matches_played", ascending=False)
        .head(20)
        .reset_index()
    )

    return matches, overall_wins, wins_by_season, average_scores, venue_summary


try:
    matches, overall_wins, wins_by_season, average_scores, venue_summary = load_data()
except FileNotFoundError:
    st.error(
        "I couldn't find Task1/data/matches.csv or deliveries.csv. "
        "Keep this folder beside Task1 in the AscentLabs repository."
    )
    st.stop()
except Exception as error:
    st.error(f"Could not read the IPL files: {error}")
    st.stop()

seasons = sorted(matches["season"].dropna().unique().tolist())
st.caption(
    f"Loaded {len(matches):,} matches from seasons {seasons[0]}–{seasons[-1]}. "
    "This historical dataset does not include 2023."
)

with st.expander("What data can the assistant use?"):
    st.write("The app sends grouped totals and averages to the AI service, not the raw CSV rows.")
    st.write("Available summaries: total wins by team, wins by team and season, average first-innings score by season, and venue scoring summaries.")
    st.write("The assistant cannot answer questions outside these summaries or seasons.")

def make_context():
    wins_table = wins_by_season.to_string(index=False)
    return f"""You answer questions using only the verified IPL summary data below.
Never invent a value. If the requested season, team, or detail is absent, say so.
This dataset covers seasons {seasons[0]} through {seasons[-1]}; it has no 2023 data.
Explain briefly how a number was counted when useful. Distinguish correlation or
summary from cause. If a question cannot be answered from these summaries, say
which data would be needed.

Total matches: {len(matches)}
Seasons present: {seasons}

Overall match wins by team:
{overall_wins.to_string(index=False)}

Match wins by season and team:
{wins_table}

Average first-innings score by season:
{average_scores}

Venue summaries (20 venues with the most recorded matches):
{venue_summary.to_string(index=False)}
"""


def answer_from_data(question: str) -> str:
    """Answer common IPL questions directly from the prepared summaries."""
    text = question.casefold()
    year_match = re.search(r"\b20\d{2}\b", text)
    year = int(year_match.group()) if year_match else None

    if any(word in text for word in ("win", "won", "victor", "champion")):
        if year is not None:
            season_rows = wins_by_season[wins_by_season["season"] == year]
            if season_rows.empty:
                return f"The dataset has no match-win summary for {year}. It covers {seasons[0]}–{seasons[-1]}."
            most_wins = season_rows["wins"].max()
            teams = season_rows.loc[season_rows["wins"] == most_wins, "winner"].tolist()
            names = ", ".join(teams)
            return f"In {year}, {names} had the most wins in the dataset, with {int(most_wins)}."

        leader = overall_wins.iloc[0]
        return f"Across {seasons[0]}–{seasons[-1]}, {leader['team']} had the most wins, with {int(leader['wins'])}."

    if any(word in text for word in ("score", "scoring", "runs", "innings")):
        if year is not None:
            score = average_scores.get(year)
            if score is None:
                return f"The dataset has no scoring summary for {year}. It covers {seasons[0]}–{seasons[-1]}."
            return f"The average first-innings score in {year} was {score:.1f} runs."

        low_year, low_score = min(average_scores.items(), key=lambda item: item[1])
        high_year, high_score = max(average_scores.items(), key=lambda item: item[1])
        return (
            f"Average first-innings scores ranged from {low_score:.1f} runs in {low_year} "
            f"to {high_score:.1f} runs in {high_year}."
        )

    if any(word in text for word in ("venue", "ground", "stadium")):
        top_venues = venue_summary.nlargest(3, "average_first_innings")
        lines = [
            f"{row.venue}: {row.average_first_innings:.1f} runs across {int(row.matches_played)} matches"
            for row in top_venues.itertuples(index=False)
        ]
        return "Highest average first-innings scores among the 20 most-played venues:\n\n" + "\n".join(f"- {line}" for line in lines)

    leader = overall_wins.iloc[0]
    return (
        "I can answer questions about team wins, wins by season, average first-innings scores, "
        "and venue scoring. For example: “Which team had the most wins in 2019?” "
        f"Across all included seasons, the wins leader was {leader['team']} ({int(leader['wins'])} wins)."
    )


st.subheader("Ask a question")
st.write("For example: “Which team had the most wins in 2019?” or “How did average first-innings scores change by season?”")

api_key = os.getenv("OPENAI_API_KEY")
if not api_key or OpenAI is None:
    st.info("Local data mode is active. You can ask about wins, seasons, scores, and venues without an API key.")
client = OpenAI(api_key=api_key) if api_key and OpenAI is not None else None
model = os.getenv("OPENAI_MODEL", "gpt-6.1-sol")
if "messages" not in st.session_state:
    st.session_state.messages = []
if "api_unavailable" not in st.session_state:
    st.session_state.api_unavailable = False

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about the IPL dataset")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    answer = None
    if client is not None and not st.session_state.api_unavailable:
        history = [
            {"role": item["role"], "content": item["content"]}
            for item in st.session_state.messages
        ]
        try:
            with st.spinner("Checking the dataset summaries..."):
                response = client.responses.create(
                    model=model,
                    instructions=make_context(),
                    input=history,
                    max_output_tokens=350,
                )
                answer = response.output_text
        except Exception:
            st.session_state.api_unavailable = True
            st.info("The API is unavailable, so I’m answering from the local IPL summaries instead.")

    if answer is None:
        answer = answer_from_data(question)

    with st.chat_message("assistant"):
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
