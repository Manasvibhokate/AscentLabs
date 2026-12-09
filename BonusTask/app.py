from pathlib import Path
import os

import pandas as pd
import streamlit as st
from openai import OpenAI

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


st.subheader("Ask a question")
st.write("For example: “Which team had the most wins in 2019?” or “How did average first-innings scores change by season?”")

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    st.info(
        "To enable chat, set an OpenAI API key in the OPENAI_API_KEY environment "
        "variable, then restart this app. The key is never saved in this project."
    )
    st.stop()

client = OpenAI(api_key=api_key)
model = os.getenv("OPENAI_MODEL", "gpt-6.1-sol")
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about the IPL dataset")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Send only the small aggregate context and chat text, not the source CSV files.
    history = [
        {"role": item["role"], "content": item["content"]}
        for item in st.session_state.messages
    ]
    try:
        with st.chat_message("assistant"):
            with st.spinner("Checking the dataset summaries..."):
                response = client.responses.create(
                    model=model,
                    instructions=make_context(),
                    input=history,
                    max_output_tokens=350,
                )
                answer = response.output_text
                st.markdown(answer)
        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )
    except Exception as error:
        st.error(
            "The request could not be completed. Check your API key, model name, "
            "internet connection, and API account usage, then try again."
        )
        st.caption(str(error))
