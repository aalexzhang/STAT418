FROM docker.io/library/python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /frontend

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --uid 10001 app
USER app

# Bake Natural Earth shapefiles into the image so maps don't download them at runtime
RUN python -c "import cartopy.io.shapereader as s; \
[s.natural_earth(resolution=r, category=c, name=n) \
 for r in ('110m', '50m', '10m') \
 for c, n in [('physical', 'land'), ('physical', 'ocean'), ('physical', 'coastline'), \
              ('cultural', 'admin_0_boundary_lines_land')]]"

COPY streamlit_app.py .

EXPOSE 8501

# Cloud Run injects PORT; default to 8501 for local runs
CMD ["sh", "-c", "exec streamlit run streamlit_app.py --server.port ${PORT:-8501} --server.address 0.0.0.0"]
