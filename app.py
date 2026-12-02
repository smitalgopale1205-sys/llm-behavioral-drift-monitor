"""
app.py
------
Streamlit dashboard for the LLM Behavioral Stability & Drift Monitor.

This file is responsible for:
- The UI (sidebar + main page sections)
- Reading user inputs
- Running an experiment (calling llm.py + analyzer.py)
- Saving results (calling database.py)
- Displaying results, history, and drift analysis

Run with:  streamlit run app.py
"""

import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import database
import llm
import analyzer

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
load_dotenv()  # reads GROQ_API_KEY from a local .env file

st.set_page_config(
    page_title="LLM Behavioral Stability & Drift Monitor",
    layout="wide",
)

# One shared database connection + table creation, cached for the session.
@st.cache_resource
def get_db_connection():
    conn = database.get_connection()
    database.init_db(conn)
    return conn

conn = get_db_connection()

DEFAULT_PROMPT = "Explain machine learning to a beginner using a simple real-world example."


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("LLM Behavioral Stability & Drift Monitor")
st.caption("Evaluate response consistency and monitor behavioral changes over time.")
st.divider()

# ---------------------------------------------------------------------------
# Sidebar - experiment settings
# ---------------------------------------------------------------------------
st.sidebar.header("Experiment Settings")

model = st.sidebar.selectbox(
    "Groq Model",
    options=llm.AVAILABLE_MODELS,
    help="The Groq model used to generate responses. Edit AVAILABLE_MODELS "
         "in llm.py if Groq adds/removes models."
)

temperature = st.sidebar.slider(
    "Temperature",
    min_value=0.0,
    max_value=1.0,
    value=0.1,
    step=0.05,
    help="Temperature controls randomness. Lower values (e.g. 0.1) make "
         "responses more repeatable. Higher values (e.g. 0.7) make responses "
         "more varied. Useful for testing sensitivity to generation settings."
)

num_runs = st.sidebar.slider(
    "Number of Runs",
    min_value=2,
    max_value=10,
    value=5,
    help="How many times the same prompt is sent to the model. More runs "
         "give a more reliable consistency score."
)

prompt_version = st.sidebar.text_input(
    "Prompt Version",
    value="V1",
    help="Label used to track different versions of the prompt over time "
         "(e.g. V1, V2)."
)

run_clicked = st.sidebar.button("Run Experiment", type="primary", use_container_width=True)

st.sidebar.divider()


# ---------------------------------------------------------------------------
# Section 1: Experiment Configuration
# ---------------------------------------------------------------------------
st.header("1. Experiment Configuration")

prompt = st.text_area("Prompt", value=DEFAULT_PROMPT, height=100)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Model", model)
col2.metric("Temperature", temperature)
col3.metric("Number of Runs", num_runs)
col4.metric("Prompt Version", prompt_version)

# ---------------------------------------------------------------------------
# Section 2: Run Experiment
# ---------------------------------------------------------------------------
st.header("2. Run Experiment")

if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_experiment_id" not in st.session_state:
    st.session_state.last_experiment_id = None

if run_clicked:
    # --- Basic input validation ---
    if num_runs < 2:
        st.error("Number of Runs must be at least 2 (needed to compare responses).")
    elif not prompt.strip():
        st.error("Prompt cannot be empty.")
    else:
        try:
            client = llm.get_groq_client()
        except llm.LLMError as e:
            st.error(str(e))
            client = None

        if client is not None:
            responses = []
            progress_bar = st.progress(0, text="Starting experiment...")
            error_occurred = False

            for i in range(num_runs):
                try:
                    text, response_time = llm.query_model(client, prompt, model, temperature)
                    responses.append({
                        "run_number": i + 1,
                        "response_text": text,
                        "response_time": response_time,
                    })
                except llm.LLMError as e:
                    st.error(f"Run {i + 1} failed: {e}")
                    error_occurred = True
                    break

                progress_bar.progress(
                    (i + 1) / num_runs,
                    text=f"Completed run {i + 1} of {num_runs}..."
                )

            if not error_occurred and len(responses) >= 2:
                with st.spinner("Analyzing responses (embeddings + consistency score)..."):
                    result = analyzer.analyze_experiment(responses)

                # Save to database
                try:
                    experiment_data = {
                        "timestamp": database.now_timestamp(),
                        "prompt": prompt,
                        "prompt_version": prompt_version,
                        "model": model,
                        "temperature": temperature,
                        "num_runs": num_runs,
                        "consistency_score": result["consistency_score"],
                        "avg_word_count": result["avg_word_count"],
                        "avg_sentence_count": result["avg_sentence_count"],
                        "avg_response_time": result["avg_response_time"],
                    }
                    experiment_id = database.save_experiment(conn, experiment_data)
                    database.save_responses(conn, experiment_id, result["responses"])

                    st.session_state.last_result = result
                    st.session_state.last_experiment_id = experiment_id
                    st.success(f"Experiment #{experiment_id} completed and saved.")
                except Exception as e:
                    st.error(f"Database error while saving experiment: {e}")
            elif not error_occurred:
                st.error("Not enough successful responses were collected to run analysis.")

# ---------------------------------------------------------------------------
# Section 3 & 4: show results of the most recent experiment (if any)
# ---------------------------------------------------------------------------
result = st.session_state.last_result

if result is not None:
    st.header("3. Behavioral Stability Analysis")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Consistency Score", f"{result['consistency_score']}%")
    m2.metric("Average Response Time", f"{result['avg_response_time']} sec")
    m3.metric("Average Word Count", f"{result['avg_word_count']}")
    m4.metric("Average Sentence Count", f"{result['avg_sentence_count']}")

    st.caption(
        "Note: a high consistency score means the model produced semantically "
        "similar responses across runs.  "
        
    )

    st.header("4. Response Analysis")
    df_responses = pd.DataFrame(result["responses"])[
        ["run_number", "response_text", "word_count", "sentence_count", "response_time"]
    ]
    df_responses.columns = ["Run #", "Response", "Word Count", "Sentence Count", "Response Time (s)"]
    st.dataframe(df_responses, use_container_width=True, hide_index=True)

    with st.expander("View individual responses in full"):
        for r in result["responses"]:
            st.markdown(f"**Run {r['run_number']}** (time: {round(r['response_time'], 2)}s)")
            st.write(r["response_text"])
            st.markdown("---")
else:
    st.info("Run an experiment to see stability analysis and response details.")

# ---------------------------------------------------------------------------
# Section 5: Historical Experiments
# ---------------------------------------------------------------------------
st.header("5. Historical Experiments")

all_experiments = database.get_all_experiments(conn)

if all_experiments:
    df_history = pd.DataFrame(all_experiments)
    display_df = df_history[[
        "id", "timestamp", "prompt_version", "model",
        "temperature", "num_runs", "consistency_score"
    ]].copy()
    display_df.columns = [
        "Experiment ID", "Date/Time", "Prompt Version", "Model",
        "Temperature", "Runs", "Consistency Score (%)"
    ]
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # Chart: consistency score across experiments over time
    chart_df = df_history.sort_values("id")[["id", "consistency_score"]].set_index("id")
    chart_df.columns = ["Consistency Score (%)"]
    st.line_chart(chart_df)
else:
    st.info("No experiments saved yet. Run an experiment above to get started.")

