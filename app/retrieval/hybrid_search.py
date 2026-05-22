from sqlalchemy.orm import Session
from sqlalchemy import text

from rank_bm25 import BM25Okapi

from app.models import Document
from app.retrieval.embeddings import generate_embedding


def semantic_search(db: Session, query: str, allowed_access, top_k=5):
    query_embedding = generate_embedding(query)

    sql = text("""
        SELECT *
        FROM documents
        WHERE access_level = ANY(:allowed_access)
        ORDER BY embedding <=> :query_embedding
        LIMIT :top_k
    """)

    results = db.execute(
        sql,
        {
            "allowed_access": allowed_access,
            "query_embedding": query_embedding,
            "top_k": top_k
        }
    )

    return results.fetchall()


def bm25_search(db: Session, query: str, allowed_access, top_k=5):
    docs = db.query(Document).filter(
        Document.access_level.in_(allowed_access)
    ).all()

    if not docs:
        return []

    corpus = [doc.content for doc in docs]

    tokenized = [doc.split() for doc in corpus]

    bm25 = BM25Okapi(tokenized)

    scores = bm25.get_scores(query.split())

    ranked = sorted(
        zip(docs, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [doc for doc, score in ranked[:top_k]]


def hybrid_search(db: Session, query: str, allowed_access, top_k=5):
    semantic = semantic_search(
        db,
        query,
        allowed_access,
        top_k
    )

    keyword = bm25_search(
        db,
        query,
        allowed_access,
        top_k
    )

    merged = {}

    for row in semantic:
        merged[row.id] = row

    for doc in keyword:
        merged[doc.id] = doc

    return list(merged.values())[:top_k]