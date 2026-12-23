# Frontend — Streamlit App

Interactive map of predicted Northern Gannet habitat suitability.

## Features
- Month slider with named months
- Period selector and compare mode (present | future | difference map), shown only
  when the API's `/health` lists a future period
- Cartopy map of the 0.25° ocean grid; Natural Earth shapefiles are baked into the image
- Cached API calls via st.cache_data

## Run Locally
```bash
streamlit run streamlit_app.py
```
Requires the `API_URL` environment variable to point at the FastAPI base URL
(e.g. `http://localhost:8000`).

## Container
```bash
podman build -t gannet-app:0.3.0 .
podman run -p 8501:8501 --cpus 1 --memory 2g -e API_URL=http://host.containers.internal:8000 gannet-app:0.3.0
```
