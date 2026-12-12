# DataLens AI

DataLens AI is an intelligent dataset suitability analyzer. The stateless FastAPI
backend provides CSV inspection, exploratory analysis, data quality checks, target
and feature analysis, heuristic leakage warnings, a deterministic readiness
heuristic, and optional Gemini-based recommendations. It does not modify uploaded
data or train models.

## Backend setup

From the repository root, create and activate a virtual environment, then install
the backend dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

Copy `backend/.env.example` to `backend/.env` to configure the optional AI
recommendations and upload limit. Set `GOOGLE_API_KEY` from Google AI Studio and
optionally choose `GEMINI_MODEL` (defaults to `gemini-4-neon`) and
`GEMINI_TIMEOUT_SECONDS`. Never commit the `.env` file. The statistical endpoints
and readiness scoring work when the API key is unset; recommendation responses
then report `ai_availability.status` as `missing_api_key`.

Start the API from the repository root:

```bash
uvicorn backend.main:app --reload
```

The health endpoint is at `http://127.0.0.1:8000/health`; interactive API
documentation is available at `http://127.0.0.1:8000/docs`.

## API

- `GET /health` — service status.
- `POST /api/dataset/inspect` — multipart CSV upload; returns shape, column types,
  unique counts, and a small preview.
- `POST /api/dataset/analyze` — multipart CSV upload with `problem_type`
  (`classification` or `regression`) and `target_column` form fields; returns EDA,
  quality, target, feature, and potential leakage analyses.
- `POST /api/dataset/recommendations` — JSON statistical summary from the analyze
  response plus `problem_type` and `target_column`; returns deterministic readiness
  scoring and, when configured, validated structured Gemini recommendations.

The recommendation request accepts aggregate statistics only; previews and dataset
rows are not passed to Gemini. Prompt summaries are bounded, and uploaded names and
metadata are treated as untrusted data. The readiness score is a custom heuristic,
not a scientifically validated measure of model suitability or expected accuracy.
Gemini recommendations are advisory, do not report invented experimental results,
and are returned separately from the deterministic score.

Uploads are limited to 10 MB by default. Override with `MAX_UPLOAD_SIZE_MB` in
`backend/.env`. Target rows with missing values are excluded from target-dependent
statistics and feature analysis and are reported in the response. Infinite
numeric values are counted as quality issues and ignored in finite-value
statistics. Leakage findings are heuristic risks, not confirmation.

## Tests

```bash
pytest backend/tests
```

## Frontend

The `frontend/` directory contains a minimal Streamlit setup shell for the later
frontend phase. The statistical analysis implementation is in `backend/`.
