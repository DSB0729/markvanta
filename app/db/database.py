"""
database.py - one place that knows how to connect to PostgreSQL.

Reads DATABASE_URL from your .env file, for example:
    DATABASE_URL=postgresql://postgres:postgres@localhost:5433/pdfquiz
"""

import os

import psycopg
from dotenv import load_dotenv

load_dotenv(override=True)


def get_connection() -> psycopg.Connection:
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL not found. Add it to your .env file.")
    return psycopg.connect(url)
