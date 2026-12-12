# DataLens AI

**Intelligent Dataset Suitability Analyzer**

DataLens AI is a college-project-ready MVP for inspecting CSV datasets, explaining
statistical data quality and machine-learning suitability, and generating optional
Gemini recommendations. The application does not modify uploaded datasets or train
models.

## Problem statement

Choosing a dataset and preparing it for machine learning requires checking schema,
missing values, duplicates, target quality, feature associations, and potential
leakage. These checks are often spread across manual scripts and can be hard for
beginners to interpret. DataLens AI presents the analysis in one dashboard and
provides a structured preparation report.

## Objectives and key features

- Inspect CSV files through a FastAPI REST API.
- Summarize dataset shape, types, descriptive statistics, histograms, and box-plot
  statistics.
- Detect missing and infinite values, duplicates, constant and high-cardinality
  features, near-constant features, identifier-like columns, and potential outliers.
- Preserve pandas dtypes and separately report heuristic semantic types such as
  continuous, discrete, binary, categorical, ordinal, datetime, identifier, and
  constant.
- Analyze classification or regression targets, feature correlations, mutual
  information, and heuristic leakage risks.
- Calculate a deterministic, explicitly heuristic dataset-readiness score.
- Optionally generate schema-validated preprocessing, feature, model, and evaluation
  recommendations with LangChain and Google Gemini.
- Explore analysis and download JSON or Markdown reports in a Streamlit dashboard.
- Keep statistical analysis usable when Gemini is not configured or available.

## Technology stack

| Technology | Role |
| --- | --- |
| Python | Application and analysis implementation. |
| Pandas | CSV parsing, column summaries, descriptive statistics, and quality checks. |
| NumPy | Numeric distributions, finite-value handling, and histogram calculations. |
| Scikit-learn | Mutual-information association metrics for classification/regression. No model is trained. |
| FastAPI | Stateless REST API for inspection, analysis, and recommendation requests. |
| Pydantic | Request validation and structured API/LLM response schemas. |
| Streamlit | Interactive analytics dashboard and report downloads. |
| Plotly | Interactive charts based only on backend-returned statistics. |
| LangChain | Prompt templates and structured output integration. |
| Google Gemini | Optional natural-language dataset-specific recommendations. |
| Requests | Frontend-to-backend HTTP communication. |
| python-dotenv | Local `.env` configuration loading. |
| Pytest | Backend, API-client, and visualization tests. |

## System architecture

```mermaid
flowchart LR
    U[User / CSV] --> F[Streamlit frontend]
    F -->|HTTP multipart: inspect| B[FastAPI backend]
    F -->|HTTP multipart: analyze| B
    F -->|HTTP JSON: recommendations| B
    B --> V[CSV validation]
    V --> S[Statistical analysis services]
    S --> R[Analysis JSON]
    B --> Q[Deterministic readiness scoring]
    B --> L[LangChain recommendation engine]
    L --> G[Google Gemini API]
    G --> L
    Q --> O[Recommendation API response]
    L --> O
    R --> F
    O --> F
    F --> P[Plotly charts and downloadable reports]
```

The frontend does not import backend Python modules. It communicates with FastAPI
using HTTP requests and renders only the returned aggregate statistics. Backend
requests and analyses are stateless; the frontend retains the current upload and
results in Streamlit session state.

## Application workflow

1. Select one of the included synthetic examples or upload a CSV.
2. The frontend calls `POST /api/dataset/inspect` once for the selected file and
   displays its name, size, preview, columns, and inferred data types.
3. Select a classification/regression task and target column.
4. Choose **Analyze Dataset** to call `POST /api/dataset/analyze`.
5. Review the overview, data-quality, and ML-suitability tabs. These results do not
   require Gemini.
6. Separately choose **Generate AI recommendations** to request readiness scoring
   and optional structured recommendations. Gemini receives a bounded JSON summary,
   never the uploaded rows or preview.
7. Download statistical JSON, a Markdown recommendation report, or a combined
   readiness JSON report.

The frontend avoids duplicate requests during ordinary Streamlit reruns. Changing
the dataset, target, or problem type invalidates prior statistical and recommendation
results. Successful AI responses are retained in session state.

## Project structure

```text
DataLens-AI/
├── backend/
│   ├── ai/
│   │   ├── llm.py
│   │   ├── prompts.py
│   │   └── recommendation_engine.py
│   ├── routes/
│   │   ├── analysis.py
│   │   └── recommendations.py
│   ├── schemas/
│   │   ├── analysis.py
│   │   └── recommendations.py
│   ├── services/
│   │   ├── data_analyzer.py
│   │   ├── dataset_validator.py
│   │   ├── feature_analyzer.py
│   │   ├── feature_typing.py
│   │   ├── leakage_detector.py
│   │   ├── quality_analyzer.py
│   │   ├── readiness_scoring.py
│   │   └── target_analyzer.py
│   ├── tests/
│   ├── utils/
│   │   └── helpers.py
│   ├── config.py
│   ├── main.py
│   ├── requirements.txt
│   └── .env.example
├── datasets/
│   ├── classification.csv
│   ├── regression.csv
│   ├── missing_duplicates.csv
│   ├── class_imbalance.csv
│   └── target_leakage.csv
├── frontend/
│   ├── .streamlit/config.toml
│   ├── tests/
│   ├── api_client.py
│   ├── app.py
│   ├── components.py
│   ├── styles.py
│   ├── visualization.py
│   ├── requirements.txt
│   └── .env.example
├── .gitignore
└── README.md
```

All included sample datasets are small, synthetic, and intended only for
demonstration and testing.

## Backend API

Start the backend from the repository root at `http://localhost:8000`.

### `GET /health`

Returns `{"status": "ok"}` when the API is available.

### `POST /api/dataset/inspect`

Accepts `multipart/form-data` with a CSV field named `file`. Returns dimensions,
column names and types, unique counts, descriptive statistics, numerical
distributions, box-plot summaries, and a five-row preview.

### `POST /api/dataset/analyze`

Accepts `multipart/form-data` containing:

- `file`: CSV file.
- `problem_type`: `classification` or `regression`.
- `target_column`: selected target name.

Returns the dataset summary, quality analysis, target analysis, feature analysis,
and potential leakage warnings. It does not include preview records. The API accepts
UTF-8 CSVs up to the configured upload size and at most 500 columns.

### `POST /api/dataset/recommendations`

Accepts a JSON body containing the statistical analysis response above plus
`problem_type` and `target_column`. It returns deterministic readiness scoring,
category deductions, an AI availability status, and a structured recommendations
report when Gemini is configured and responds successfully. Invalid output is
corrected at most twice; safe field-level diagnostics identify rejected content.
Provider errors are distinguished from invalid structured output and statistical
consistency failures. Independently valid sections may be returned as a partial
report, with unavailable sections explicitly listed.

The readiness score is a custom heuristic, not a scientifically validated measure
of model suitability or expected accuracy. A critical validation failure overrides
the status category, but does not erase the numerical score. Candidate algorithms
are not experimentally evaluated or accuracy-ranked.

Interactive API documentation is available at `http://localhost:8000/docs`.

## Installation and configuration

Python 3.11 or newer is recommended. From the project root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
pip install -r frontend/requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`.

Copy the example environment files if you want to configure values locally:

```bash
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env
```

Set `BACKEND_URL` in `frontend/.env` to the FastAPI base URL. It defaults to
`http://localhost:8000`.

### Gemini configuration

Create a Gemini API key in Google AI Studio and set it in `backend/.env`:

```dotenv
GOOGLE_API_KEY=your-google-api-key
GEMINI_MODEL=gemini-4-neon
GEMINI_TIMEOUT_SECONDS=30
MAX_UPLOAD_SIZE_MB=10
```

`GEMINI_MODEL` defaults to `gemini-4-neon`; use a model available to your API
account. Keep API keys in the ignored `.env` file and never commit them. Without a
key, the analysis dashboard and deterministic readiness endpoint continue to work;
the recommendation response reports `missing_api_key`.

## Run the application

Open two terminals from the project root. Start the API:

```bash
source .venv/bin/activate
uvicorn backend.main:app --reload
```

Then start Streamlit:

```bash
source .venv/bin/activate
streamlit run frontend/app.py
```

Open the Streamlit URL printed by the command (normally
`http://localhost:8501`).

## Demonstration datasets

Use the **Dataset source** selector in the dashboard to load a sample:

- `classification.csv` — binary classification.
- `regression.csv` — continuous numeric target.
- `missing_duplicates.csv` — missing cells and repeated records.
- `class_imbalance.csv` — imbalanced binary target.
- `target_leakage.csv` — deliberately duplicated target and post-outcome field.

The examples are included as CSV files; no generation script or network download is
required. They are small synthetic examples and do not establish expected model
performance.

## Testing

Run all backend and frontend tests from the project root:

```bash
source .venv/bin/activate
pytest backend/tests frontend/tests
```

Backend tests cover CSV inspection/analysis, semantic feature typing, data quality,
target handling, leakage heuristics, scoring, recommendation schemas, and mocked
Gemini success/failure and bounded correction paths. Invalid recommendations receive
at most two correction retries using the same compact statistical summary and safe,
field-level validation feedback. If only list sections remain invalid, those items
are removed and reported as unavailable; if structured output remains invalid, the
API returns deterministic readiness scoring with an actionable AI availability
diagnostic. No unvalidated recommendation is presented as reliable. Frontend tests
cover REST request shapes, error handling, dashboard state, exports, and chart
construction from returned statistics.
The test suite does not make paid Gemini calls or require internet access.

## Limitations

- The readiness score is heuristic and is not validated against model performance.
- Semantic feature types are heuristics based on dtypes, observed values, names, and
  limited date/identifier patterns. CSVs do not retain domain metadata or categorical
  ordering; confirm inferred roles and especially encoded categories against a data
  dictionary.
- Identifier detection uses multiple signals (such as identifier-like names with
  multiple values, UUID patterns, or consecutive zero-/one-based integer sequences).
  Unique continuous values alone are not considered identifiers.
- IQR outlier counts are reported only for inferred quantitative features and are
  statistical flags, not invalid-data determinations. If the IQR is zero, the method
  reports the count as unavailable rather than classifying every deviation as an
  outlier.
- Low-cardinality integer-valued features receive low-confidence semantic typing.
  Compact integer codes (within the inferred -1 to 10 range) are excluded from
  quantitative outlier analysis until domain metadata clarifies whether they are
  counts or encoded categories; non-compact values are treated as quantitative
  provisionally.
- A column is flagged near-constant when one observed value accounts for at least
  95% of its non-missing values and the dataset has at least 20 rows; this remains a
  review heuristic, not evidence that the feature should be removed.
- Correlation is limited to the first 100 eligible numeric columns; mutual information
  is limited to 250 input features and uses a deterministic sample of at most 50,000
  usable rows. The API reports these limits and omitted columns. Very high-dimensional
  datasets therefore have partial relationship statistics.
- Mutual information is univariate statistical association, not proof of predictive
  importance, causation, or that a feature is useless. Low scores do not justify
  automatic removal.
- Leakage detection combines exact-target-copy checks, repeated-value association
  checks, name patterns, and identifier/group hints. These findings include evidence,
  uncertainty, severity, and verification steps; none proves leakage without domain
  and prediction-time review.
- The readiness score preserves fixed category weights (30/15/20/20/15). It excludes
  target missingness from the completeness category, avoids summing overlapping
  duplicate rates, and does not penalize high-cardinality features or statistical
  outliers by themselves. Category deductions and their formulas are returned with
  the score; critical validation failures override status only.
- AI output receives Pydantic validation and deterministic checks for supported
  algorithms, a simple baseline, problem-appropriate metrics, known feature
  references, and supplied leakage findings. Leakage severity/evidence are taken
  from the deterministic summary rather than requiring exact LLM wording. Structured
  action/status fields are used for conditional preprocessing advice. Corrections are
  bounded; remaining invalid sections are omitted with diagnostics, and free-text
  reasoning still cannot be guaranteed factually correct.
- No preprocessing pipeline is applied and no models are trained.
- Recommendations depend on API access, configured model availability, and Gemini
  response quality. They are advisory.
- Dataset uploads are processed in memory and not persisted by the backend.
- The application has no authentication or authorization and is intended for local
  educational use, not deployment with sensitive datasets.

## Future enhancements

- Add configurable preprocessing previews without mutating original data.
- Support more file formats and larger-data processing.
- Add user-reviewed domain metadata to improve leakage assessment.
- Add deployment hardening, access control, and operational monitoring where needed.
- Validate recommendation quality with human-reviewed datasets and evaluation studies.

## Why not LangGraph or RAG?

This MVP uses one bounded request: it calculates statistics, sends a compact summary
to one language model call, validates the response, and returns it. A graph workflow
would add orchestration complexity without a need for multiple stateful agents or
branching tasks. RAG and vector databases are also unnecessary because the
recommendations use the current dataset's computed statistics rather than searching
an external document collection. The deterministic analysis and scoring remain
ordinary Python code.
