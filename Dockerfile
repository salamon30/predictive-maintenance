# The Streamlit demo. The model and the manual text are in the repo; the
# NASA data is downloaded at build time (checksum verified).
FROM python:3.11-slim

# libgomp1: OpenMP runtime LightGBM needs on Linux; curl/unzip: data download
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl unzip \
 && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .
# NASA data, and the embedding model for manual search, so the first visitor does not wait
RUN ./scripts/download_data.sh \
 && python -c "from pdm.manual import load_manual; assert load_manual().mode == 'hybrid'"

EXPOSE 8501
HEALTHCHECK CMD curl -fsS http://localhost:8501/_stcore/health || exit 1
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
