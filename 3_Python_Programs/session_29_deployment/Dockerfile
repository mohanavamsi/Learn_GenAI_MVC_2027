# Session 29 - Package the API. Build from the 3_Python_Programs/ folder so common/ is included:
#   docker build -f session_29_deployment/Dockerfile -t mvc-genai-api .
#   docker run -p 8000:8000 -e GEMINI_API_KEY=$GEMINI_API_KEY mvc-genai-api
FROM python:3.12-slim
WORKDIR /app
COPY session_29_deployment/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY common/ common/
COPY session_29_deployment/api_fastapi.py .
ENV PORT=8000
CMD ["sh", "-c", "uvicorn api_fastapi:app --host 0.0.0.0 --port ${PORT}"]
