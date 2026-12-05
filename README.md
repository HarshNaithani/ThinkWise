# The AI Learning Companion — Teach, Don't Tell

A production-ready Socratic tutoring web application built for the PromptWars hackathon. The tutor guides learners through a pinned **Binary Search** problem using a deterministic Python state machine paired with **Google Gemini (`gemini-2.5-flash`)** structured JSON outputs.

## Architecture & Tech Stack
- **Backend:** Python 3.11, Flask, Gunicorn (`app.py`)
- **AI Integration:** `google-genai` SDK calling `gemini-2.5-flash` with `response_mime_type="application/json"` and strict Pydantic schema (`TutorEvaluation`)
- **Frontend:** Responsive, high-contrast, accessible HTML5/CSS3/Vanilla JS (`templates/index.html`)
- **Testing & Deployment:** `pytest` (`tests/test_tutor.py`) and Cloud Run-ready `Dockerfile` (port `8080`)

## Deterministic Tutoring Rules (`process_turn`)
- **Strict Grounding:** 100% grounded in the Binary Search Concept Card and pinned problem (`[3, 8, 12, 17, 23, 31, 38, 42, 56]`, target `31`).
- **Max 3 Turns:** Every submitted turn increments `turn_count`; submissions after Turn 3 are blocked.
- **Max 2 Progressive Hints:** Partial/incorrect answers receive Hint 1 (bounds & first `mid`) or Hint 2 (boundary updates), never leaking index `5`.
- **Max 1 Neutral Clarification (Turn 1 only):** Allowed only when essential info is ambiguous/missing without numeric errors, contains zero numbers/clues, lowers max hints to `1`, and never penalizes the final label.
- **Guardrails:** Empty, off-topic, and prompt-injection inputs consume a turn and redirect neutrally without incrementing `hint_count`.
- **Show Solution / Turn 3 Exhaustion:** Immediately reveals the worked reference solution, assigns `Getting Started`, and ends the run.
- **End-of-Run Understanding Summary:** Assigns `Demonstrated Understanding`, `Developing`, or `Getting Started` with evidence and 1 personalized next-step recommendation.
- **Graceful Fallback:** Automatically enters `[Fallback Mode — AI temporarily unavailable]` if `GEMINI_API_KEY` is missing or the Gemini API call fails.

## Local Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env and set GEMINI_API_KEY=<your-key>

python app.py
# Visit http://localhost:8080
```

## Running Tests

```bash
pytest -v
```

## Google Cloud Run Deployment

```bash
gcloud run deploy ai-learning-companion \
  --source . \
  --port 8080 \
  --set-env-vars GEMINI_API_KEY=your_key_here \
  --allow-unauthenticated
```
# ThinkWise
