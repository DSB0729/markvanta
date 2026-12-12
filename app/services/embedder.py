"""
embedder.py - turn text into vectors (embeddings) with a local model.

Default model: all-MiniLM-L6-v2  ->  384 numbers per text, reads at most 256
tokens (anything longer is silently cut off). The first run downloads about
90 MB, then it is cached on your machine.

To try another model with the same 384 dimensions (so the database does not
change), set EMBEDDING_MODEL in .env, for example:
    EMBEDDING_MODEL=BAAI/bge-small-en-v1.5      (reads up to 512 tokens)
If a model has a different dimension, the vector(384) columns must change too.
"""

import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv(override=True)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


def model_name() -> str:
    return os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL)


@lru_cache(maxsize=1)
def get_model():
    # Imported here so that merely importing this file stays fast, and so
    # tests that do not need the model never load PyTorch.
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name())
    get_dim = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    dim = get_dim()
    if dim != EMBEDDING_DIM:
        raise RuntimeError(
            f"{model_name()} produces {dim}-dimensional vectors but the database "
            f"expects {EMBEDDING_DIM}. Use a 384-dimension model or change the schema."
        )
    return model


def max_tokens() -> int:
    """How many tokens the model actually reads."""
    return int(get_model().max_seq_length)


def embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Embed many texts. Vectors are normalised (length 1), which is what
    cosine-similarity search in pgvector expects."""
    if not texts:
        return []
    vectors = get_model().encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    """Embed one question (used for retrieval on Day 5)."""
    return embed_texts([text])[0]


def count_tokens(texts: list[str]) -> list[int]:
    """Real token count per text, including the 2 special tokens the model adds."""
    tokenizer = get_model().tokenizer
    encoded = tokenizer(texts, add_special_tokens=True, truncation=False)
    return [len(ids) for ids in encoded["input_ids"]]
