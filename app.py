import json
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd

from src.llm_client import call_model

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "test_questions.json"
PROMPT_V1_PATH = BASE_DIR / "prompts" / "system_v1.txt"
PROMPT_V2_PATH = BASE_DIR / "prompts" / "system_v2.txt"
RESULTS_DIR = BASE_DIR / "results"


def load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@st.cache_data
def load_questions():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_prompts():
    system_v1 = load_text(PROMPT_V1_PATH)
    system_v2 = load_text(PROMPT_V2_PATH)
    return system_v1, system_v2


def run_experiment(questions, system_prompt, prompt_version, num_runs, temperature):
    records = []
    for q in questions:
        for run_id in range(1, num_runs + 1):
            answer = call_model(
                system_prompt=system_prompt,
                user_message=q["question"],
                temperature=temperature,
            )
            records.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "question_id": q["id"],
                    "category": q["category"],
                    "question": q["question"],
                    "expected_behavior": q["expected_behavior"],
                    "prompt_version": prompt_version,
                    "run_id": run_id,
                    "answer": answer,
                }
            )
    return pd.DataFrame(records)


def main():
    st.set_page_config(page_title="Prompt Optimization QA", layout="wide")

    st.title("🔧 Prompt Optimization QA Harness")
    st.markdown(
        "Interactively test different **system prompts** and measure answer consistency."
    )

    questions = load_questions()
    system_v1, system_v2 = load_prompts()

    st.sidebar.header("Configuration")
    mode = st.sidebar.radio(
        "Prompt mode",
        ["Compare v1 vs v2", "Single prompt (custom/v1/v2)"],
    )

    num_runs = st.sidebar.slider("Runs per question", 1, 5, 3, 1)
    temperature = st.sidebar.slider("Temperature", 0.0, 1.5, 0.9, 0.1)

    if mode == "Single prompt (custom/v1/v2)":
        prompt_choice = st.sidebar.selectbox(
            "Base prompt",
            ["system_v1 (baseline)", "system_v2 (improved)", "Custom"],
        )

        if prompt_choice == "system_v1 (baseline)":
            system_prompt_default = system_v1
        elif prompt_choice == "system_v2 (improved)":
            system_prompt_default = system_v2
        else:
            system_prompt_default = system_v2

        system_prompt = st.sidebar.text_area(
            "System prompt", value=system_prompt_default, height=300
        )
    else:
        system_prompt = None

    tab_questions, tab_run, tab_results = st.tabs(
        ["📝 Test Questions", "▶️ Run Experiments", "📊 Results"]
    )

    with tab_questions:
        st.subheader("Test Question Set")
        st.dataframe(pd.DataFrame(questions), use_container_width=True)

    with tab_run:
        st.subheader("Run Experiments")

        if st.button("Run now"):
            with st.spinner("Calling the model and collecting answers..."):
                if mode == "Compare v1 vs v2":
                    df_v1 = run_experiment(
                        questions, system_v1, "v1", num_runs, temperature
                    )
                    df_v2 = run_experiment(
                        questions, system_v2, "v2", num_runs, temperature
                    )
                    df_all = pd.concat([df_v1, df_v2], ignore_index=True)
                else:
                    df_all = run_experiment(
                        questions, system_prompt, "custom", num_runs, temperature
                    )

                st.session_state["results_df"] = df_all
                st.success("Experiments completed!")
                st.dataframe(df_all.head(), use_container_width=True)

    with tab_results:
        st.subheader("Results & Consistency Metrics")

        if "results_df" not in st.session_state:
            st.info("No results yet. Go to **Run Experiments** first.")
            return

        df_all = st.session_state["results_df"].copy()
        df_all["answer_len"] = df_all["answer"].str.len()

        st.markdown("### Raw Results")
        st.dataframe(df_all, use_container_width=True)

        st.markdown("### Summary by Prompt Version")
        summary = (
            df_all.groupby("prompt_version")["answer_len"]
            .describe()
            .reset_index()
        )
        st.dataframe(summary, use_container_width=True)

        st.markdown("### Per-Question Length Std Dev")
        consistency = (
            df_all.groupby(["prompt_version", "question_id"])["answer_len"]
            .std()
            .reset_index(name="length_std")
        )
        st.dataframe(consistency, use_container_width=True)

        st.markdown("### Average Length Std Dev by Prompt Version")
        avg_std = (
            consistency.groupby("prompt_version")["length_std"]
            .mean()
            .reset_index()
        )
        st.dataframe(avg_std, use_container_width=True)

        st.markdown("### Inspect a Specific Question")
        q_ids = sorted(df_all["question_id"].unique())
        selected_q = st.selectbox("Select question ID", q_ids)

        df_q = df_all[df_all["question_id"] == selected_q].copy()
        st.write("Question:", df_q["question"].iloc[0])
        st.write("Expected behavior:", df_q["expected_behavior"].iloc[0])

        st.dataframe(
            df_q[["prompt_version", "run_id", "answer_len", "answer"]]
            .sort_values(["prompt_version", "run_id"]),
            use_container_width=True,
        )


if __name__ == "__main__":
    main()