# Northern Gannet Range Prediction

An interactive species distribution modelling app that predicts Northern Gannet 
(*Morus bassanus*) habitat suitability across the Northeast Atlantic by month, for the present day and
two future periods (2041-2060 and 2081-2100, SSP5-8.5).

## Live App
- **Streamlit App**: https://gannet-app-472381907479.us-central1.run.app/
- **FastAPI Docs**: https://gannet-api-472381907479.us-central1.run.app/docs

## Project Structure
| Directory | Description |
|-----------|-------------|
| `backend/` | FastAPI model serving API |
| `frontend/` | Streamlit web application |
| `notebooks/` | EDA and model development |
| `writeup/` | Full methodology and results writeup |
| `loadtest/` | Locust load test for the API |

## Quick Start (Local)
```bash
podman-compose up --build
# Streamlit: http://localhost:8501
# API: http://localhost:8000/docs
```

## Load Test Results
Tested the live Cloud Run API with [Locust](loadtest/locustfile.py) on 2026-12-24. Each
simulated user requests a random month and period from `/predict` every 1-2 seconds,
for 60 seconds.

| Run | Users | Requests | Failures | Requests/s | Median | 95th pct. | 99th pct. |
|-----|------:|---------:|---------:|-----------:|-------:|----------:|----------:|
| Before gzip | 10 | 363 | 0 | 6.2 | 110 ms | 240 ms | 340 ms |
| Gzip, cold start | 10 | 361 | 0 | 6.1 | 110 ms | 230 ms | 1300 ms |
| Gzip, warm | 10 | 372 | 0 | 6.3 | 110 ms | 160 ms | 350 ms |
| Gzip, warm | 25 | 913 | 0 | 15.6 | 110 ms | 190 ms | 740 ms |
| Gzip, warm | 50 | 1,781 | 0 | 30.1 | 120 ms | 350 ms | 1300 ms |

- No requests failed in any run, up to 50 users (about 30 requests per second).
- The median stayed at 110-120 ms. At 50 users the slowest requests took longer, with a
  95th percentile of 350 ms and a maximum of 1.7 s.
- Gzip cut the size of one map response from about 278 KB to 74 KB (73%). It did not
  change the median response time at 10 users.
- Each row is a single 60-second run, so small differences between rows may be noise.

## Tech Stack
- **Data**: GBIF API (42,785 occurrence records), CMEMS ocean data, CMIP6 climate projections
- **Model**: XGBoost classifier (8 environmental and seasonal features)
- **API**: FastAPI + Uvicorn
- **Frontend**: Streamlit + Cartopy
- **Containerisation**: Docker/Podman
- **Deployment**: Google Cloud Run

## AI Assistant Usage
- Used Github Copilot in VSCode, Claude in browser
- Most helpful with visualizations and working with data, gave boilerplate code for modelling
- Had to change data collection code and API calls a lot, but helpful with pointing out data sources
