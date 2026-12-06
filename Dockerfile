FROM python:3.13-slim
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user . .
USER user
ENV PYTHONUNBUFFERED=1 DPR_HOSTED_DIR=/tmp/dpr_hosted
EXPOSE 8501
CMD ["streamlit", "run", "hosted_app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--server.maxUploadSize=250", "--browser.gatherUsageStats=false"]
