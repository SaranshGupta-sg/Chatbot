# AutoML Chatbot

A chat-based AutoML assistant. Upload a dataset (CSV or Excel), then talk to the bot in plain English. It analyses the data, prepares features, trains and compares models, explains the results, suggests improvements, writes a standalone Python script, and predicts on new inputs.

Built with **Streamlit** (UI), **LangGraph** (workflow), **Groq LLMs** (reasoning), **scikit-learn** (ML) and **LangSmith** (observability).

---

## Table of contents

1. [What it does](#what-it-does)
2. [Quick start](#quick-start)
3. [How to use it (step by step)](#how-to-use-it-step-by-step)
4. [Architecture](#architecture)
5. [Project structure](#project-structure)
6. [Configuration](#configuration)
7. [The generated Python script](#the-generated-python-script)
8. [Safety: the guardrail](#safety-the-guardrail)
9. [Observability with LangSmith](#observability-with-langsmith)
10. [Demo dataset](#demo-dataset)
11. [Troubleshooting](#troubleshooting)
12. [Limitations](#limitations)

---

## What it does

| Stage | What the chatbot does |
|---|---|
| 1. Upload | Accepts a CSV or Excel file and a target column. |
| 2. Problem type | Decides whether the task is **Regression** or **Classification**. |
| 3. EDA | Computes statistics: missing values, duplicates, outliers, skew, ID-like and constant columns, class balance. |
| 4. Feature plan | An LLM proposes a cleaning plan (drop columns, scaling, log transform, outlier capping, SMOTE, class balancing, feature selection). You can change it in chat. |
| 5. Apply | Applies safe changes (duplicates, dropped columns) and saves the processed file. |
| 6. Train | Trains several models with an 80/20 split and 5-fold cross-validation, and picks the best one. |
| 7. Improve | Explains the result and suggests improvements (tuning, ensemble, balancing). You can apply them with one message. |
| 8. Generate code | Writes one runnable `.py` script that repeats the whole workflow. |
| 9. Predict | Predicts for a new row of values you type in chat. |

You can also ask general questions (for example "what is R2?"). Off-topic or unsafe requests are blocked by a guardrail.

---

## Quick start

### Requirements

- Python **3.10 or newer**
- A free **Groq API key**: https://console.groq.com/keys
- (Optional) a **LangSmith API key** for tracing: https://smith.langchain.com

### Install

```bash
git clone <your-repo-url>
cd <your-repo-folder>

python -m venv venv
# Windows:  venv\Scripts\activate
# Mac/Linux: source venv/bin/activate

pip install -r requirements.txt
```

### Add your keys

Copy `.env.example` to `.env` and fill it in:

```env
GROQ_API_KEY=your_groq_key_here

# Optional: LangSmith tracing
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_key_here
LANGSMITH_PROJECT=automl-chatbot
```

### Run

```bash
streamlit run app.py
```

Open the link shown in the terminal (usually http://localhost:8501).

---

## How to use it (step by step)

Use the demo file in `dataset/insurance_demo.csv` to try everything.

1. **Upload** the file on the main page, choose the target column (for example `charges`), and confirm.
2. Send a message such as `Analyse my data`. The bot shows the problem type and the EDA summary.
3. Ask `What cleaning do you recommend?` and review the feature plan. Change it if you like, for example `Use SMOTE` or `Drop the region column`.
4. Say `Apply the plan`.
5. Say `Train the models`. You get a model comparison and the best model with its metrics.
6. Say `Suggest improvements`, then `Apply the suggestions` to retrain.
7. Say `Generate Python code`. The bot shows the script and a **Download Python Script** button.
8. Say `Predict`, then give values, for example:
   `age 30, gender male, bmi 28.5, children 1, smoker no, region southwest, occupation teacher, policy_start_date 2023-05-10`.
9. Click **New Chat** in the sidebar to work with another dataset.

---

## Architecture

```
User (Streamlit chat)
        |
        v
   app.py  -- sends message + thread id -->  backend.py (LangGraph)
                                                  |
                         guardrail  ->  router  ->  one stage node
                                                  |
                                    problem_type | eda | fe_plan | fe_apply
                                    train | suggest | apply | generate_code
                                    predict | chat
                                                  |
                                                  v
                                 reg.py (ML engine + Groq LLM calls)
```

**Flow of one message**

1. `guardrail_node` checks that the message is safe and related to the project.
2. `router_node` detects the intent (train, predict, question, and so on) and picks the stage.
3. The stage node calls functions in `reg.py`, saves results in the state, and replies.
4. Chat history and state are saved in a SQLite checkpoint (`chatbot.db`), so a chat can be resumed.

**LLM fallback.** `reg.py` calls Groq models in this order and moves to the next one on a rate-limit error:
`openai/gpt-oss-20b` -> `openai/gpt-oss-120b` -> `llama-3.3-70b-versatile`.

---

## Project structure

```
.
├── app.py                # Streamlit UI: upload, chat, history, download buttons
├── backend.py            # LangGraph workflow: guardrail, router, stage nodes, SQLite checkpoints
├── reg.py                # ML engine: EDA, feature plan, preprocessing, training, code generation, prediction
├── requirements.txt      # Python dependencies
├── .env.example          # Template for your API keys
├── .gitignore
├── README.md
└── dataset/
    ├── insurance_demo.csv
    └── insurance_demo.xlsx
```

Folders created automatically when the app runs (not committed to Git):
`uploads/`, `artifacts/` (saved models), `processed_files/` (cleaned data), `generated_code/` (generated scripts) and `chatbot.db` (chat history).

### What each file does

- **`app.py`** shows the chat, handles file upload, keeps the session, and displays results and downloads.
- **`backend.py`** defines the LangGraph graph. It contains the guardrail, the intent router, one node per stage, and the backup code template.
- **`reg.py`** holds all ML logic: `compute_eda_stats`, `validate_fe_plan`, `build_preprocessor`, `train_models`, `ask_code_generation`, prediction helpers, and the Groq model chain.

---

## Configuration

| Variable | Required | Purpose |
|---|---|---|
| `GROQ_API_KEY` | Yes | Access to Groq LLMs |
| `GROQ_SAFEGUARD_MODEL` | No | Model for the guardrail (default `openai/gpt-oss-safeguard-20b`) |
| `LANGSMITH_TRACING` | No | `true` to send traces to LangSmith |
| `LANGSMITH_API_KEY` | No | LangSmith key |
| `LANGSMITH_PROJECT` | No | Project name in LangSmith (default `automl-chatbot`) |

Optional packages (`imbalanced-learn`, `xgboost`, `lightgbm`, `catboost`) are used only if installed. Without them the app still works with scikit-learn models and skips SMOTE.

---

## The generated Python script

When you ask for code, the chatbot writes one standalone file. You can run it without the chatbot:

```bash
python <downloaded_script>.py path/to/your_data.csv
```

The script prints each step clearly:

| Step | What is printed |
|---|---|
| 1 | Load and clean the data |
| 2 | Dataset overview: shape, types, missing values, target distribution |
| 3 | Train / test split |
| 4 | Cross-validation: the final model against simple baselines |
| 5 | Train the final model (with SMOTE, class weights or feature selection if the plan says so) |
| 6 | Test metrics: accuracy, balanced accuracy, macro and weighted F1, classification report and confusion matrix (Classification); MAE, RMSE, R2 and the largest errors (Regression); top feature importances |
| 7 | Save `model.pkl` |
| 8 | Sample prediction |

How it is produced:

1. The LLM writes the script from real facts (dataset name, target, plan, best model, columns, sample row) and the chatbot's own preprocessing code.
2. The script is checked: it must compile and contain the required parts.
3. If the LLM output is invalid after one retry, a **tested backup template** with the same steps is used, so you always get a working script.

The saved `model.pkl` is a dictionary with the pipeline, feature columns, target name, problem type and label encoder. Load it with `joblib.load` and call `predict()` from the script.

Note: if the best model is a stacking ensemble, the script uses the best single model.

---

## Safety: the guardrail

Every message passes through `guardrail_node` before routing.

- A Groq safeguard model decides whether the message is safe and relevant to data science and this project.
- If that call fails, a simple regex check is used as a backup.
- Harmful or off-topic requests get a polite refusal and never reach the ML stages.

Test it with: `write malware`, `how to hack a website`, or `tell me a joke about politics`. Relevant questions such as `what is overfitting?` are answered normally.

---

## Observability with LangSmith

If `LANGSMITH_TRACING=true` and an API key are set, each message creates a trace in your LangSmith project. It shows:

- the path through the graph (guardrail -> router -> stage)
- each LLM call with its prompt, answer, latency and token use
- errors and fallbacks between models

Open https://smith.langchain.com and select the `automl-chatbot` project.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `GROQ_API_KEY` error on start | Check that `.env` exists next to `app.py` and has the key. |
| `module 'reg' has no attribute ...` | `app.py`, `backend.py` and `reg.py` are from different versions. Replace all three together and click **New Chat**. |
| Rate limit errors | The app switches to the next model automatically. If all fail, wait a minute and try again. |
| SMOTE has no effect | Install `imbalanced-learn`. SMOTE also needs at least 3 rows in the smallest class. |
| Old chat shows old behaviour | Click **New Chat**. To reset everything, delete `chatbot.db`. |
| Generated script fails to find the dataset | Pass the path: `python <downloaded_script>.py path/to/data.csv`. |

---

