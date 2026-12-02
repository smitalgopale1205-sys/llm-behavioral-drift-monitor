# LLM Behavioral Stability & Drift Monitor

An academic mid-semester project for:

**"Enhanced Method for Monitoring Behavioral Stability and Drift in Large Language Models"**

This project currently implements **Objective 1** and **Objective 2** of the larger project.

---

## 1. What the Project Does

The system sends the **same prompt** to a Large Language Model (via the Groq API) multiple times
in a row, collects all the responses, and measures how *consistent* the model's behavior is.

It then lets you save experiments to a local database and compare a new experiment against an
older one (a "baseline") to check for **behavioral drift** — a noticeable change in the model's
behavior over time, across prompt versions, or across generation settings like temperature.

---

## 2. Project Objectives

**Objective 1 — Behavioral Stability**
Identify and measure behavioral stability indicators: consistency, reliability, response
variability, and sensitivity to input/context changes. This is done by running the same prompt
multiple times and measuring:
- Semantic similarity between responses
- Consistency score
- Word count
- Sentence count
- Response generation time

**Objective 2 — Behavioral Drift Detection**
Develop a quantitative method to measure drift by comparing experiments across different time
periods, prompts, and settings. This is done by saving experiments to a database and comparing
a new experiment's metrics against a chosen baseline experiment.

> **Note:** This project only covers Objectives 1 and 2. Advanced items (ML-based drift
> classifiers, precision/recall/F1 evaluation, authentication, deployment) are intentionally
> **not** included at this stage.

---

## 3. Technologies Used

| Purpose                    | Technology                          |
|-----------------------------|--------------------------------------|
| LLM provider                 | Groq API (`groq` Python SDK)        |
| Dashboard / UI                | Streamlit                           |
| Semantic similarity          | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Similarity calculation        | scikit-learn (cosine similarity)     |
| Numeric operations            | NumPy                               |
| Tables / data handling        | pandas                              |
| Database                      | SQLite (built into Python)          |
| Secrets management             | python-dotenv (`.env` file)         |

---

## 4. Project Architecture

```
LLM-Drift-Monitor/
│
├── app.py              # Streamlit UI - ties everything together
├── llm.py              # Only file that talks to the Groq API
├── analyzer.py         # Embeddings, consistency score, drift calculation
├── database.py         # SQLite: create tables, save/load experiments
├── requirements.txt    # Python dependencies
├── .env.example        # Template for your API key file
├── .gitignore
├── README.md
└── llm_monitor.db      # Created automatically the first time you run the app
```

**How the files work together:**

- `app.py` reads user input from the sidebar (model, temperature, number of runs, prompt
  version), calls `llm.query_model()` in a loop, passes all the responses to
  `analyzer.analyze_experiment()`, and then saves the result using functions in `database.py`.
- `llm.py` knows nothing about Streamlit or SQLite — its only job is sending a prompt to Groq and
  returning the response text and the time it took.
- `analyzer.py` knows nothing about Groq or SQLite — its only job is turning raw responses into
  numbers (word counts, sentence counts, consistency score, drift comparison).
- `database.py` knows nothing about Groq or analysis — its only job is reading and writing SQLite
  rows.

---

## 5. How the System Works (Step by Step)

1. You enter a prompt, pick a Groq model, a temperature, and a number of runs.
2. When you click **Run Experiment**, the app sends the exact same prompt to Groq that many
   times, one after another (with a progress bar so you can see it working).
3. Each response's word count, sentence count, and response time are calculated.
4. All responses are converted into embeddings using the `all-MiniLM-L6-v2` Sentence Transformer
   model.
5. The cosine similarity between every unique pair of responses is calculated, then averaged.
6. That average similarity is turned into a **Consistency Score** (0–100%).
7. Everything is saved to `llm_monitor.db` as one row in `experiments` (the summary) and multiple
   rows in `responses` (one per run).
8. You can later pick any past experiment as a **baseline** and compare it with your latest
   experiment. The app calculates the absolute difference in consistency score ("drift
   difference") and labels the result **Stable** or **Possible Behavioral Drift** based on a
   configurable threshold (default: 10 percentage points).

---

## 6. How to Get a Groq API Key

1. Go to [https://console.groq.com](https://console.groq.com) and sign in / sign up.
2. Open the **API Keys** section.
3. Click **Create API Key** and copy it (you will only see it once).

---

## 7. How to Create the `.env` File

1. In the project folder, copy `.env.example` to a new file named `.env`.
2. Open `.env` and paste your key so it looks like this:

```
GROQ_API_KEY=gsk_your_actual_key_here
```

3. Save the file. **Never commit `.env` to Git** — it is already listed in `.gitignore`.

---

## 8. How to Install Dependencies (Windows)

Open a terminal (Command Prompt or PowerShell) inside the `LLM-Drift-Monitor` folder and run:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

> The first time you run the app, `sentence-transformers` will download the
> `all-MiniLM-L6-v2` model (a few hundred MB). This requires an internet connection once; after
> that it is cached locally.

---

## 9. How to Run the Application

With the virtual environment still active, run:

```
streamlit run app.py
```

Streamlit will open the dashboard in your browser (usually at `http://localhost:8501`).
The `llm_monitor.db` SQLite file is created automatically the first time the app starts.

---

## 10. How to Test Objective 1 (Behavioral Stability)

1. Keep the default prompt: *"Explain machine learning to a beginner using a simple real-world
   example."*
2. In the sidebar, set:
   - Model: `llama-3.1-8b-instant`
   - Temperature: `0.1`
   - Number of Runs: `3` (for a quick test) or `10` (for the full demonstration)
   - Prompt Version: `V1`
3. Click **Run Experiment**.
4. Look at **Section 3 (Behavioral Stability Analysis)** for the Consistency Score, average word
   count, sentence count, and response time.
5. Expand **Section 4 (Response Analysis)** to show your professor that the same prompt actually
   produced multiple, separately-generated responses.

---

## 11. How to Test Objective 2 (Drift Detection)

1. Run **Experiment 1** exactly as described above (Temperature `0.1`, Prompt Version `V1`) —
   this becomes your baseline.
2. Change the **Temperature to 0.7** (keep the same prompt and prompt version) and click **Run
   Experiment** again — this is Experiment 2.
3. Scroll to **Section 6 (Drift Analysis)**, select Experiment 1 as the **Baseline Experiment**.
4. The dashboard will show the Consistency Score for both experiments, the Drift Difference, and
   a verdict of **Stable** or **Possible Behavioral Drift**.
5. To also demonstrate prompt-version comparison: slightly reword the prompt, set **Prompt
   Version** to `V2`, run a new experiment, and compare it against a `V1` experiment the same way.

---

## 12. How the Consistency Score is Calculated

```
responses  →  Sentence Transformer  →  embeddings
           →  pairwise cosine similarity (all unique pairs)
           →  average similarity
           →  Consistency Score = average similarity × 100
```

Example: if the average pairwise cosine similarity across all responses is `0.91`, the
Consistency Score is displayed as `91%`.

**Important:** a high consistency score means the model's responses were *semantically similar*
to each other. It does **not** mean the responses are factually correct — correctness is a
separate concern from stability.

---

## 13. How Drift is Calculated

```
Drift Difference = ABS(Current Consistency Score − Baseline Consistency Score)
```

The app also shows how average word count, sentence count, and response time changed between
the baseline and the current experiment.

```
If Drift Difference <= threshold (default 10 percentage points):  "Stable"
If Drift Difference >  threshold:                                  "Possible Behavioral Drift"
```

The threshold is **project-defined and configurable** in the Drift Analysis section — it is not
an industry standard or a scientifically universal cutoff. Likewise, "Possible Behavioral Drift"
is a flag for further investigation, not a claim that the model is broken or wrong.

---

## 14. About the Groq Model List

The model dropdown is built from the `AVAILABLE_MODELS` list at the top of `llm.py`:

```python
AVAILABLE_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
]
```

Groq occasionally updates which models are available. If a model ID stops working, simply edit
this one list in `llm.py` — no other file needs to change.

---

## 15. Notes on Error Handling

The app shows friendly messages (instead of crashing) for:
- A missing or invalid `GROQ_API_KEY`
- Groq rate-limit / quota errors (the app does **not** auto-retry, to avoid worsening quota
  issues)
- Network/connection problems
- Empty responses from the model
- Invalid number of runs
- Database errors while saving

The API key is never printed to the terminal or shown in the UI.
