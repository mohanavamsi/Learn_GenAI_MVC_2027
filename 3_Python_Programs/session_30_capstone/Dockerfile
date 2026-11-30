# Session 30 - Package the StudyBuddy web app. Build from the 3_Python_Programs/ folder so common/ is included:
#   docker build -f session_30_capstone/Dockerfile -t studybuddy .
#   docker run -p 8501:8501 -e GEMINI_API_KEY=$GEMINI_API_KEY studybuddy      then open http://localhost:8501
# Keys come from -e variables at run time - never bake them into the image.
FROM python:3.12-slim
WORKDIR /app
COPY session_30_capstone/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY common/ common/
COPY session_30_capstone/ session_30_capstone/
WORKDIR /app/session_30_capstone
# build the search index (and download the small embedding model) while building the image, not on the first visit
RUN python index_notes.py
EXPOSE 8501
CMD ["streamlit", "run", "ui.py", "--server.port", "8501", "--server.address", "0.0.0.0"]
