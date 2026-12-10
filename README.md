# MarkVanta

Turn your PDFs and handwritten notes into exam-style question papers with marking schemes.
Upload study material, ask questions with page citations, and practice with 1, 2, 3 and 5 mark questions.

> MarkVanta is a student portfolio project and is not affiliated with any company of the same name.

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