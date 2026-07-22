# Groq Multi-Agent QA Exercise

This project completes the final notebook exercise without modifying the source notebook.
It reads requirements from `requirements.md` and runs a LangGraph workflow powered by Groq:

1. Requirements Analyst
2. Test Designer
3. Security Reviewer (additional agent)
4. QA Reviewer

## Setup

Use Python 3.11 or 3.12, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The Groq key is loaded from `.env`. Keep that file private; it is excluded by `.gitignore`.

## Run

```powershell
python app.py
```

Use another requirements document if needed:

```powershell
python app.py path\to\requirements.txt
```

The workflow flags missing, vague, or conflicting requirements instead of inventing facts.
