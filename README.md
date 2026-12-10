# AAVAIL revenue forecasting — learning scaffold

This AI-assisted reference implementation is intended for study and independent adaptation, not submission as exclusively your own work. Course source and data: https://github.com/aavail/ai-workflow-capstone . No other learner's solution was copied. Actual course data and Docker execution have not been verified.

## Business objective
Forecast revenue over the 30 days beginning on a requested date, for a country or the aggregate of all countries. Hypotheses to investigate: recent revenue predicts future revenue; seasonal information improves forecasts; country-specific models may outperform a simple persistence baseline. Ideal data include dated transactions, country, revenue, unique invoice/customer identifiers and stream activity.

## Setup
Download the official repository ZIP from https://github.com/aavail/ai-workflow-capstone/archive/refs/heads/master.zip and copy its `cs-train` and `cs-production` directories into this directory. Inspect the JSON column names and adapt `data_ingestion.py` if necessary. The ingestion aliases are provisional because the original files were not available in the execution environment.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_tests.py
python -c "from model import train; train('cs-train','models','reports')"
python eda.py
python app.py
```

On Windows use `.venv\Scripts\activate` instead of `source`. Inspect `reports/metrics.csv`, `reports/comparison.csv` and the generated PNGs. Write your own analysis of the actual findings; no actual dataset scores are claimed here.

## API
Use only on a local or trusted network; the example has no authentication. Train first, then query with a date that has at least 90 prior days of observed history and enough training examples. For future dates beyond the day immediately after the last observation, additional data or a forecasting extension is required.

```sh
curl -X POST http://localhost:8080/train
curl -X POST http://localhost:8080/predict -H 'Content-Type: application/json' -d '{"country":"United Kingdom","date":"2019-01-01"}'
curl -X POST http://localhost:8080/predict -H 'Content-Type: application/json' -d '{"country":"all","date":"2019-01-01"}'
curl http://localhost:8080/logfile
curl http://localhost:8080/health
```
Dates above are illustrative: select a supported date and exact country from your ingested data.

## Evaluation design
Ridge, random forest and gradient boosting are compared with a trailing-30-day revenue baseline using MAE on a chronological holdout. The training labels are separated from the holdout by the forecast horizon. The holdout is used to select the model, so it is a validation estimate, not an independent final test. Historical API predictions retrain on data prior to the request date, but model family selection may still reflect later training data. For strict backtesting select the family using only earlier observations or use a separate validation and test period. Missing transaction days are treated as zero revenue; confirm this assumption with the data.

## Monitoring
`python monitoring.py --logs logs/events.jsonl --data cs-production` joins logged predictions to matured 30-day actuals and reports MAE by country. The production dataset must contain the entire target window; incomplete windows are skipped. To run an authentic production simulation, progressively add observed production days to training, forecast each subsequent day and evaluate once outcomes mature. This simulation has not been run here.

## Docker
```sh
docker build -t aavail-workflow .
docker run --rm aavail-workflow python run_tests.py
docker run --rm -p 127.0.0.1:8080:8080 aavail-workflow
```
Run `/train` inside the running container before predictions. For persistence mount model and log directories. Docker build and runtime are unverified here.

## Review checklist
- API/model/logger tests: `tests/test_workflow.py`
- Unified runner: `run_tests.py`
- Test isolation: temporary fixture, models, reports and logs
- Ingestion: `data_ingestion.py`
- Model comparison and country-specific forecasts: `model.py`
- Monitoring: `monitoring.py`
- EDA and baseline visualization: `eda.py`
- Container definition: `Dockerfile`

## Verification status
Four synthetic-data tests passed (ingestion, model, unknown country, logger); API test could not start because Flask was unavailable. Python compilation succeeded. Official dataset download, actual EDA/metrics, API execution, Docker build and production simulation remain unverified. Independently validate and adapt the code before publishing. Follow the course honor code and disclose AI assistance where required.
