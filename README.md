# PDF & Image Study Assistant

Upload PDFs or images of your study material, ask questions with cited answers,
and generate exam-style questions (1, 2, 3 and 5 marks) from your own notes.

## Status
Work in progress. Week 1: ingestion and retrieval core.

## Planned features
- PDF and image upload (vision model reads handwriting, screenshots, diagrams)
- Retrieval-augmented Q&A with page citations
- Marks-based question paper generation with marking points
- Weak-topic tracking

## Tech stack
Python, PostgreSQL + pgvector, FastAPI, Streamlit, Gemini API, sentence-transformers

## Setup
1. `python -m venv venv` and activate it
2. `python -m pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and add your own API key
4. `docker compose up -d`
5. `python check_db.py`